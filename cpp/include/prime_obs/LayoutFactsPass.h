#pragma once

#include <memory>
#include <string>

namespace mlir {
class Pass;

namespace triton::prime_obs {

/// Runtime options accepted by the native LayoutFacts pass.
///
/// The plugin callback accepts the same fields as `key=value` strings. Keeping
/// the transport structure independent of MLIR command-line options makes the
/// Python and `triton-opt` entry points share one implementation.
struct LayoutFactsConfig {
  std::string output = "-";
  std::string stage = "auto";
  std::string source = "prime_triton_plugin";
  std::string target;
  std::string kernel;
  std::string artifactHash;
  std::string captureId;
  std::string timestamp;
  std::string parseError;
};

std::unique_ptr<Pass> createLayoutFactsPass(const LayoutFactsConfig &config = {});

/// Register `--prime-layout-facts` with MLIR's textual pass pipeline.
void registerLayoutFactsPass();

} // namespace triton::prime_obs
} // namespace mlir
