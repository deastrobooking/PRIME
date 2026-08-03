#include "prime_obs/LayoutFactsPass.h"

#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

#include "triton/Dialect/TritonGPU/IR/Types.h"
#include "triton/Version.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace mlir::triton::prime_obs {
namespace {

constexpr llvm::StringLiteral kSchemaVersion = "1.0.0";

struct FactDescriptor {
  llvm::StringLiteral kind;
  const char *classification;
};

static std::optional<FactDescriptor> describeOperation(llvm::StringRef name) {
  // The v1 schema intentionally limits facts to five kinds. Pure shape/layout
  // operations are recorded because their placement explains where a later
  // ttg.convert_layout came from; Triton defines these operations themselves
  // as register-local views.
  if (name == "ttg.convert_layout")
    return FactDescriptor{"layout_conversion", "unknown"};
  if (name == "tt.trans" || name == "tt.reshape" ||
      name == "tt.broadcast" || name == "tt.expand_dims" ||
      name == "tt.join" || name == "tt.split" || name == "tt.cat" ||
      name == "ttg.memdesc_trans" || name == "ttg.memdesc_reshape")
    return FactDescriptor{"layout_conversion", "register_only"};

  if (name == "tt.load" || name == "tt.descriptor_load" ||
      name == "ttg.local_load" || name == "ttng.tmem_load")
    return FactDescriptor{"load",
                          name.starts_with("ttg.local_")
                              ? "shared_memory"
                              : nullptr};
  if (name == "tt.store" || name == "tt.descriptor_store" ||
      name == "ttg.local_store" || name == "ttng.tmem_store")
    return FactDescriptor{"store",
                          name.starts_with("ttg.local_")
                              ? "shared_memory"
                              : nullptr};

  if (name == "tt.dot" || name == "tt.dot_scaled" ||
      name == "ttng.warp_group_dot")
    return FactDescriptor{"dot", nullptr};
  if (name == "tt.reduce" || name == "tt.scan")
    return FactDescriptor{"reduction", nullptr};
  return std::nullopt;
}

static std::string printType(Type type) {
  std::string storage;
  llvm::raw_string_ostream os(storage);
  type.print(os);
  return storage;
}

static std::string printAttribute(Attribute attribute) {
  std::string storage;
  llvm::raw_string_ostream os(storage);
  attribute.print(os);
  return storage;
}

static std::string printLocation(Location location) {
  std::string storage;
  llvm::raw_string_ostream os(storage);
  location.print(os);
  return storage;
}

static std::string printValue(Value value, AsmState &asmState) {
  std::string storage;
  llvm::raw_string_ostream os(storage);
  value.printAsOperand(os, asmState);
  return storage;
}

static std::optional<int64_t> estimateBytes(Type type) {
  auto shaped = dyn_cast<ShapedType>(type);
  if (!shaped || !shaped.hasRank() || !shaped.hasStaticShape())
    return std::nullopt;

  Type elementType = shaped.getElementType();
  uint64_t elementBits = 0;
  if (elementType.isIntOrFloat()) {
    elementBits = elementType.getIntOrFloatBitWidth();
  } else if (auto complexType = dyn_cast<ComplexType>(elementType)) {
    Type complexElement = complexType.getElementType();
    if (!complexElement.isIntOrFloat())
      return std::nullopt;
    elementBits = 2ULL * complexElement.getIntOrFloatBitWidth();
  } else {
    // Pointer width is target-dependent. Guessing it here would turn a
    // structural fact into a misleading traffic estimate.
    return std::nullopt;
  }

  uint64_t elements = 1;
  for (int64_t dimension : shaped.getShape()) {
    if (dimension < 0)
      return std::nullopt;
    const uint64_t unsignedDimension = static_cast<uint64_t>(dimension);
    if (unsignedDimension != 0 &&
        elements > std::numeric_limits<uint64_t>::max() / unsignedDimension)
      return std::nullopt;
    elements *= unsignedDimension;
  }
  if (elementBits != 0 &&
      elements > std::numeric_limits<uint64_t>::max() / elementBits)
    return std::nullopt;
  const uint64_t totalBits = elements * elementBits;
  const uint64_t bytes = totalBits / 8 + (totalBits % 8 != 0);
  if (bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
    return std::nullopt;
  return static_cast<int64_t>(bytes);
}

static std::string encodingFor(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type)) {
    if (Attribute layout = tensor.getEncoding())
      return printAttribute(layout);
    return {};
  }

  auto descriptor = dyn_cast<gpu::MemDescType>(type);
  if (!descriptor)
    return {};

  // A MemDescType's semantics are not fully represented by getEncoding():
  // memory space, mutability, and a distinct allocation shape can all change
  // lowering behavior. Keep the same comma-separated tail emitted by the
  // dialect's type printer so native and text shaped-type payloads align.
  std::string storage;
  llvm::raw_string_ostream os(storage);
  bool hasComponent = false;
  const auto append = [&](llvm::StringRef value) {
    if (hasComponent)
      os << ", ";
    os << value;
    hasComponent = true;
  };
  if (Attribute layout = descriptor.getEncoding())
    append(printAttribute(layout));
  if (Attribute memorySpace = descriptor.getMemorySpace())
    append(printAttribute(memorySpace));
  if (descriptor.getMutableMemory())
    append("mutable");
  if (descriptor.getAllocShape() != descriptor.getShape()) {
    std::string allocationShape;
    llvm::raw_string_ostream shapeStream(allocationShape);
    for (auto [index, dimension] :
         llvm::enumerate(descriptor.getAllocShape())) {
      if (index != 0)
        shapeStream << 'x';
      shapeStream << dimension;
    }
    append(allocationShape);
  }
  return storage;
}

static llvm::json::Object describeType(Type type) {
  llvm::json::Array shape;
  std::string dtype = printType(type);
  llvm::json::Value encoding(nullptr);

  if (auto shaped = dyn_cast<ShapedType>(type)) {
    dtype = printType(shaped.getElementType());
    if (shaped.hasRank()) {
      for (int64_t dimension : shaped.getShape()) {
        if (ShapedType::isDynamic(dimension))
          shape.emplace_back(nullptr);
        else
          shape.emplace_back(dimension);
      }
    }
  }
  if (std::string layout = encodingFor(type); !layout.empty())
    encoding = std::move(layout);

  llvm::json::Object result;
  result["raw"] = printType(type);
  result["shape"] = std::move(shape);
  result["dtype"] = std::move(dtype);
  result["encoding"] = std::move(encoding);
  return result;
}

static std::optional<int64_t> estimateOperationBytes(Operation *operation) {
  // Results are the clearest representation of loads and layout transforms.
  // Stores have no results, so fall back to the first statically-sized,
  // non-pointer operand. Tensor-of-pointer operands naturally return null.
  for (Value result : operation->getResults())
    if (auto bytes = estimateBytes(result.getType()))
      return bytes;
  for (Value operand : operation->getOperands())
    if (auto bytes = estimateBytes(operand.getType()))
      return bytes;
  return std::nullopt;
}

static bool containsSharedEncoding(llvm::StringRef encoding) {
  return encoding.contains_insensitive("shared") ||
         encoding.contains_insensitive("tmem") ||
         encoding.contains_insensitive("tensor_memory");
}

static const char *classifyLayoutConversion(Operation *operation) {
  if (operation->getNumOperands() == 0 || operation->getNumResults() == 0)
    return "unknown";
  const std::string source = encodingFor(operation->getOperand(0).getType());
  const std::string target = encodingFor(operation->getResult(0).getType());
  if (!source.empty() && source == target)
    return "register_only";
  if (containsSharedEncoding(source) || containsSharedEncoding(target))
    return "shared_memory";

  // A distributed-to-distributed conversion can lower to register moves,
  // shuffles, shared memory, or a mixture. The TTGIR op alone is insufficient
  // to distinguish those paths; report uncertainty rather than over-claim.
  return "unknown";
}

static std::string getParentFunctionName(Operation *operation) {
  for (Operation *parent = operation->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (auto name = parent->getAttrOfType<StringAttr>(
            SymbolTable::getSymbolAttrName()))
      return name.getValue().str();
  }
  return {};
}

static std::string getKernelName(ModuleOp module) {
  std::string firstSymbol;
  std::string publicSymbol;
  module.walk([&](Operation *operation) {
    auto symbol = operation->getAttrOfType<StringAttr>(
        SymbolTable::getSymbolAttrName());
    if (!symbol)
      return;
    if (firstSymbol.empty())
      firstSymbol = symbol.getValue().str();
    auto visibility = operation->getAttrOfType<StringAttr>(
        SymbolTable::getVisibilityAttrName());
    if (publicSymbol.empty() && visibility && visibility.getValue() == "public")
      publicSymbol = symbol.getValue().str();
  });
  return publicSymbol.empty() ? firstSymbol : publicSymbol;
}

static std::string inferStage(ModuleOp module) {
  bool hasTritonGPUOperation = false;
  module.walk([&](Operation *operation) {
    hasTritonGPUOperation |=
        operation->getName().getStringRef().starts_with("ttg.") ||
        operation->getName().getStringRef().starts_with("ttng.") ||
        operation->getName().getStringRef().starts_with("amdg.");
  });
  return hasTritonGPUOperation ? "ttgir" : "ttir";
}

static std::string getTarget(ModuleOp module) {
  Attribute target = module->getAttr("ttg.target");
  if (!target)
    target = module->getAttr("target");
  if (!target)
    return "unknown";
  if (auto stringTarget = dyn_cast<StringAttr>(target))
    return stringTarget.getValue().str();
  return printAttribute(target);
}

static std::string sha256(llvm::StringRef input) {
  llvm::SHA256 hash;
  hash.update(input);
  const std::array<uint8_t, 32> digest = hash.final();
  return llvm::toHex(llvm::ArrayRef<uint8_t>(digest), /*LowerCase=*/true);
}

static std::string stableJsonFingerprint(llvm::json::Object object) {
  std::string canonicalJson;
  llvm::raw_string_ostream os(canonicalJson);
  os << llvm::json::Value(std::move(object));
  return sha256(canonicalJson);
}

static bool isLowercaseSha256(llvm::StringRef value) {
  return value.size() == 64 &&
         llvm::all_of(value, [](char character) {
           return llvm::isDigit(character) ||
                  (character >= 'a' && character <= 'f');
         });
}

static bool isValidIdentifier(llvm::StringRef value) {
  return !value.empty() && llvm::none_of(value, [](char character) {
           return character == ' ' || character == '\t' || character == '\n' ||
                  character == '\r' || character == '\f' || character == '\v';
         });
}

static std::optional<unsigned> parseFixedDigits(llvm::StringRef value,
                                                size_t offset, size_t count) {
  if (offset > value.size() || count > value.size() - offset)
    return std::nullopt;
  unsigned parsed = 0;
  for (size_t index = offset; index < offset + count; ++index) {
    if (!llvm::isDigit(value[index]))
      return std::nullopt;
    parsed = parsed * 10 + static_cast<unsigned>(value[index] - '0');
  }
  return parsed;
}

static bool isLeapYear(unsigned year) {
  return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
}

static unsigned daysInMonth(unsigned year, unsigned month) {
  constexpr unsigned days[] = {0,  31, 28, 31, 30, 31, 30,
                               31, 31, 30, 31, 30, 31};
  if (month == 0 || month > 12)
    return 0;
  if (month == 2 && isLeapYear(year))
    return 29;
  return days[month];
}

/// Accept the UTC subset of RFC 3339 emitted by the Python model:
/// YYYY-MM-DDTHH:MM:SS[.fraction]Z. Being deliberately narrower than the
/// complete offset grammar prevents the native observer from writing a value
/// that Python's datetime.fromisoformat subsequently rejects.
static bool isValidUtcRfc3339(llvm::StringRef value) {
  if (value.size() < 20 || value[4] != '-' || value[7] != '-' ||
      value[10] != 'T' || value[13] != ':' || value[16] != ':' ||
      value.back() != 'Z')
    return false;

  if (value.size() == 20) {
    if (value[19] != 'Z')
      return false;
  } else {
    // A fractional component must contain at least one decimal digit.
    if (value.size() < 22 || value[19] != '.')
      return false;
    for (size_t index = 20; index + 1 < value.size(); ++index)
      if (!llvm::isDigit(value[index]))
        return false;
  }

  const auto year = parseFixedDigits(value, 0, 4);
  const auto month = parseFixedDigits(value, 5, 2);
  const auto day = parseFixedDigits(value, 8, 2);
  const auto hour = parseFixedDigits(value, 11, 2);
  const auto minute = parseFixedDigits(value, 14, 2);
  const auto second = parseFixedDigits(value, 17, 2);
  if (!year || !month || !day || !hour || !minute || !second || *year == 0)
    return false;
  return *day >= 1 && *day <= daysInMonth(*year, *month) && *hour <= 23 &&
         *minute <= 59 && *second <= 59;
}

static std::string currentTimestamp() {
  const std::time_t now = std::chrono::system_clock::to_time_t(
      std::chrono::system_clock::now());
  std::tm utc{};
#if defined(_WIN32)
  gmtime_s(&utc, &now);
#else
  gmtime_r(&now, &utc);
#endif
  char buffer[32]{};
  if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &utc) ==
      0)
    return "1970-01-01T00:00:00Z";
  return buffer;
}

static std::string moduleFingerprint(ModuleOp module) {
  std::string storage;
  llvm::raw_string_ostream os(storage);
  module.print(os);
  return sha256(storage);
}

static llvm::json::Object sourceLocation(Location location) {
  llvm::json::Object result;
  if (auto file = location.findInstanceOf<FileLineColLoc>()) {
    result["file"] = file.getFilename().str();
    result["line"] = static_cast<int64_t>(std::max(file.getLine(), 1U));
    result["column"] = static_cast<int64_t>(std::max(file.getColumn(), 1U));
  } else {
    result["file"] = nullptr;
    result["line"] = 1;
    result["column"] = 1;
  }
  return result;
}

static std::string makeFactId(llvm::StringRef artifactHash,
                              llvm::StringRef operation, int64_t ordinal,
                              Location location) {
  llvm::json::Object payload;
  payload["artifact_hash"] = artifactHash.str();
  payload["operation"] = operation.str();
  payload["ordinal"] = ordinal;
  payload["location"] = sourceLocation(location);
  return "fact-" + stableJsonFingerprint(std::move(payload)).substr(0, 24);
}

static std::string joinOperationNames(Value value) {
  llvm::SmallVector<std::string> names;
  for (Operation *user : value.getUsers())
    names.push_back(user->getName().getStringRef().str());
  llvm::sort(names);
  names.erase(std::unique(names.begin(), names.end()), names.end());
  std::string joined;
  llvm::raw_string_ostream os(joined);
  llvm::interleaveComma(names, os);
  return joined;
}

static llvm::json::Object collectAttributes(Operation *operation,
                                            const FactDescriptor &descriptor) {
  llvm::json::Object attributes;
  for (NamedAttribute attribute : operation->getAttrs())
    attributes[attribute.getName().strref()] =
        printAttribute(attribute.getValue());

  if (std::string function = getParentFunctionName(operation);
      !function.empty())
    attributes["prime.function"] = std::move(function);

  attributes["prime.ir_location"] = printLocation(operation->getLoc());
  if (operation->getNumOperands() > 0) {
    if (Operation *producer = operation->getOperand(0).getDefiningOp())
      attributes["prime.producer"] =
          producer->getName().getStringRef().str();
  }
  if (operation->getNumResults() > 0) {
    std::string consumers = joinOperationNames(operation->getResult(0));
    if (!consumers.empty())
      attributes["prime.consumers"] = std::move(consumers);
  }

  if (descriptor.kind == "layout_conversion" &&
      operation->getNumOperands() > 0 && operation->getNumResults() > 0) {
    const std::string source =
        encodingFor(operation->getOperand(0).getType());
    const std::string target =
        encodingFor(operation->getResult(0).getType());
    if (!source.empty())
      attributes["prime.source_encoding"] = source;
    if (!target.empty())
      attributes["prime.target_encoding"] = target;
  }
  return attributes;
}

static llvm::json::Object makeFact(Operation *operation,
                                   const FactDescriptor &descriptor,
                                   int64_t ordinal,
                                   llvm::StringRef artifactHash,
                                   AsmState &asmState) {
  llvm::json::Array results;
  llvm::json::Array operands;
  llvm::json::Array inputTypes;
  llvm::json::Array resultTypes;
  for (Value result : operation->getResults()) {
    results.emplace_back(printValue(result, asmState));
    resultTypes.emplace_back(describeType(result.getType()));
  }
  for (Value operand : operation->getOperands()) {
    operands.emplace_back(printValue(operand, asmState));
    inputTypes.emplace_back(describeType(operand.getType()));
  }

  const std::string operationName =
      operation->getName().getStringRef().str();
  const char *classification = descriptor.classification;
  if (operationName == "ttg.convert_layout")
    classification = classifyLayoutConversion(operation);

  llvm::json::Object fact;
  fact["fact_id"] = makeFactId(artifactHash, operationName, ordinal,
                                operation->getLoc());
  fact["kind"] = descriptor.kind.str();
  fact["operation"] = operationName;
  fact["ordinal"] = ordinal;
  fact["location"] = sourceLocation(operation->getLoc());
  fact["results"] = std::move(results);
  fact["operands"] = std::move(operands);
  fact["input_types"] = std::move(inputTypes);
  fact["result_types"] = std::move(resultTypes);
  fact["attributes"] = collectAttributes(operation, descriptor);
  if (auto bytes = estimateOperationBytes(operation))
    fact["estimated_bytes"] = *bytes;
  else
    fact["estimated_bytes"] = nullptr;
  if (classification)
    fact["classification"] = classification;
  else
    fact["classification"] = nullptr;
  return fact;
}

class LayoutFactsPass final
    : public PassWrapper<LayoutFactsPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LayoutFactsPass)

  LayoutFactsPass() = default;
  explicit LayoutFactsPass(const LayoutFactsConfig &config)
      : parseError(config.parseError) {
    output = config.output;
    stage = config.stage;
    source = config.source;
    target = config.target;
    kernel = config.kernel;
    artifactHash = config.artifactHash;
    captureId = config.captureId;
    timestamp = config.timestamp;
  }
  LayoutFactsPass(const LayoutFactsPass &other)
      : PassWrapper<LayoutFactsPass, OperationPass<ModuleOp>>(other),
        parseError(other.parseError) {}

  llvm::StringRef getArgument() const final { return "prime-layout-facts"; }
  llvm::StringRef getDescription() const final {
    return "Emit read-only Triton layout facts as PRIME JSON";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!parseError.empty()) {
      module.emitError() << "invalid LayoutFacts plugin argument: "
                         << parseError;
      signalPassFailure();
      return;
    }

    const std::string resolvedArtifactHash = artifactHash.getValue().empty()
                                                 ? moduleFingerprint(module)
                                                 : artifactHash.getValue();
    if (!isLowercaseSha256(resolvedArtifactHash)) {
      module.emitError()
          << "artifact_hash must be a 64-character lowercase SHA-256";
      signalPassFailure();
      return;
    }
    const std::string resolvedStage =
        stage.getValue() == "auto" || stage.getValue().empty()
            ? inferStage(module)
            : stage.getValue();
    const std::string resolvedTarget =
        target.getValue().empty() ? getTarget(module) : target.getValue();
    std::string resolvedKernel = kernel.getValue().empty()
                                     ? getKernelName(module)
                                     : kernel.getValue();
    if (resolvedKernel.empty())
      resolvedKernel = "unknown";
    llvm::json::Object captureIdentity;
    captureIdentity["source"] = source.getValue();
    captureIdentity["compiler"] = "triton";
    captureIdentity["compiler_version"] = TRITON_VERSION;
    captureIdentity["target"] = resolvedTarget;
    captureIdentity["kernel"] = resolvedKernel;
    captureIdentity["stage"] = resolvedStage;
    captureIdentity["artifact_hash"] = resolvedArtifactHash;
    const std::string resolvedCaptureId =
        captureId.getValue().empty()
            ? "capture-" +
                  stableJsonFingerprint(std::move(captureIdentity)).substr(0, 24)
            : captureId.getValue();
    if (!isValidIdentifier(resolvedCaptureId)) {
      module.emitError() << "capture_id must be nonempty and contain no whitespace";
      signalPassFailure();
      return;
    }
    const std::string resolvedTimestamp =
        timestamp.getValue().empty() ? currentTimestamp() : timestamp.getValue();
    if (!isValidUtcRfc3339(resolvedTimestamp)) {
      module.emitError()
          << "timestamp must use UTC RFC 3339 form "
             "YYYY-MM-DDTHH:MM:SS[.fraction]Z";
      signalPassFailure();
      return;
    }

    llvm::json::Object metadata;
    metadata["capture_id"] = resolvedCaptureId;
    metadata["timestamp"] = resolvedTimestamp;
    metadata["source"] = source.getValue();
    metadata["compiler"] = "triton";
    metadata["compiler_version"] = TRITON_VERSION;
    metadata["target"] = resolvedTarget;
    metadata["kernel"] = resolvedKernel;
    metadata["stage"] = resolvedStage;
    metadata["artifact_hash"] = resolvedArtifactHash;

    llvm::json::Array facts;
    AsmState asmState(module);
    int64_t ordinal = 0;
    module.walk([&](Operation *operation) {
      if (auto descriptor =
              describeOperation(operation->getName().getStringRef()))
        facts.emplace_back(makeFact(operation, *descriptor, ordinal++,
                                    resolvedArtifactHash, asmState));
    });

    llvm::json::Object report;
    report["schema_version"] = kSchemaVersion.str();
    report["metadata"] = std::move(metadata);
    report["facts"] = std::move(facts);
    report["metrics"] = llvm::json::Array{};

    std::error_code error;
    if (output.getValue() == "-") {
      llvm::json::OStream(llvm::outs(), /*IndentSize=*/2)
          .value(llvm::json::Value(std::move(report)));
      llvm::outs() << '\n';
    } else if (output.getValue() == "stderr") {
      llvm::json::OStream(llvm::errs(), /*IndentSize=*/2)
          .value(llvm::json::Value(std::move(report)));
      llvm::errs() << '\n';
    } else {
      llvm::raw_fd_ostream stream(output.getValue(), error,
                                  llvm::sys::fs::OF_Text);
      if (error) {
        module.emitError() << "cannot open LayoutFacts output '"
                           << output.getValue()
                           << "': " << error.message();
        signalPassFailure();
        return;
      }
      llvm::json::OStream(stream, /*IndentSize=*/2)
          .value(llvm::json::Value(std::move(report)));
      stream << '\n';
    }
    markAllAnalysesPreserved();
  }

private:
  Option<std::string> output{
      *this, "output",
      llvm::cl::desc("JSON path, '-' for stdout, or 'stderr'"),
      llvm::cl::init("-")};
  Option<std::string> stage{
      *this, "stage", llvm::cl::desc("Compiler stage or 'auto'"),
      llvm::cl::init("auto")};
  Option<std::string> source{
      *this, "source", llvm::cl::desc("Capture source identifier"),
      llvm::cl::init("prime_triton_plugin")};
  Option<std::string> target{*this, "target",
                             llvm::cl::desc("Override target metadata"),
                             llvm::cl::init("")};
  Option<std::string> kernel{*this, "kernel",
                             llvm::cl::desc("Override kernel name"),
                             llvm::cl::init("")};
  Option<std::string> artifactHash{
      *this, "artifact-hash",
      llvm::cl::desc("Override the lowercase SHA-256 artifact hash"),
      llvm::cl::init("")};
  Option<std::string> captureId{
      *this, "capture-id",
      llvm::cl::desc("Override the lowercase SHA-256 capture id"),
      llvm::cl::init("")};
  Option<std::string> timestamp{
      *this, "timestamp", llvm::cl::desc("Override the RFC3339 timestamp"),
      llvm::cl::init("")};
  std::string parseError;
};

} // namespace

std::unique_ptr<Pass> createLayoutFactsPass(const LayoutFactsConfig &config) {
  return std::make_unique<LayoutFactsPass>(config);
}

void registerLayoutFactsPass() { PassRegistration<LayoutFactsPass>(); }

} // namespace mlir::triton::prime_obs
