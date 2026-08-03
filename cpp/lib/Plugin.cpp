#include "prime_obs/LayoutFactsPass.h"

#include "mlir/Pass/PassManager.h"
#include "triton/Tools/PluginUtils.h"
#include "triton/Version.h"

#include "llvm/ADT/StringRef.h"

#include <string>
#include <iterator>
#include <vector>

namespace {

using mlir::triton::prime_obs::LayoutFactsConfig;

static LayoutFactsConfig parseArguments(const std::vector<std::string> &args) {
  LayoutFactsConfig config;
  for (const std::string &argument : args) {
    const auto [key, value] = llvm::StringRef(argument).split('=');
    if (key.empty() || value.empty()) {
      config.parseError = "expected key=value, got '" + argument + "'";
      break;
    }
    if (key == "output")
      config.output = value.str();
    else if (key == "stage")
      config.stage = value.str();
    else if (key == "source")
      config.source = value.str();
    else if (key == "target")
      config.target = value.str();
    else if (key == "kernel")
      config.kernel = value.str();
    else if (key == "artifact_hash" || key == "artifact-hash")
      config.artifactHash = value.str();
    else if (key == "capture_id" || key == "capture-id")
      config.captureId = value.str();
    else if (key == "timestamp")
      config.timestamp = value.str();
    else {
      config.parseError = "unknown key '" + key.str() + "'";
      break;
    }
  }
  return config;
}

static void addLayoutFactsPass(mlir::PassManager *passManager,
                               const std::vector<std::string> &args) {
  passManager->addPass(
      mlir::triton::prime_obs::createLayoutFactsPass(parseArguments(args)));
}

static void registerLayoutFactsPass() {
  mlir::triton::prime_obs::registerLayoutFactsPass();
}

constexpr char kPluginName[] = "PrimeLayoutFacts";
constexpr char kPluginVersion[] = "0.1.0";

} // namespace

using namespace mlir::triton;

TRITON_PLUGIN_API plugin::PluginInfo *tritonGetPluginInfo() {
  // Triton 3.7 exposes PassInfo::name directly in Python, while post-3.7 main
  // prefixes it with `add_` through passes.plugin.extend_with(). Registering a
  // callback-only alias keeps `passes.plugin.add_layout_facts` available in
  // both without registering the textual MLIR pass twice.
  static plugin::PassInfo passes[] = {
      {"layout_facts", kPluginVersion, addLayoutFactsPass,
       registerLayoutFactsPass},
      {"add_layout_facts", kPluginVersion, addLayoutFactsPass, nullptr},
  };
  static plugin::PluginInfo info = {
      TRITON_PLUGIN_API_VERSION,
      kPluginName,
      kPluginVersion,
      passes,
      std::size(passes),
      nullptr,
      0,
      nullptr,
      0,
      TRITON_VERSION,
  };
  return &info;
}
