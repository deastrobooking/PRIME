if(NOT TRITON_OPT OR NOT PLUGIN OR NOT INPUT OR NOT REPORT OR NOT IR_OUTPUT)
  message(FATAL_ERROR "The plugin test was invoked without all required paths")
endif()

set(_environment "TRITON_PLUGIN_PATHS=${PLUGIN}")
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND TRITON_LIBRARY)
  list(APPEND _environment "LD_PRELOAD=${TRITON_LIBRARY}")
elseif(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin" AND TRITON_LIBRARY)
  list(APPEND _environment "DYLD_INSERT_LIBRARIES=${TRITON_LIBRARY}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env ${_environment}
          "${TRITON_OPT}" "${INPUT}"
          "--prime-layout-facts=output=${REPORT} stage=ttgir timestamp=2026-08-03T00:00:00Z"
          -o "${IR_OUTPUT}"
  RESULT_VARIABLE _result
  OUTPUT_VARIABLE _stdout
  ERROR_VARIABLE _stderr)
if(NOT _result EQUAL 0)
  message(FATAL_ERROR
    "triton-opt failed (${_result})\nstdout:\n${_stdout}\nstderr:\n${_stderr}")
endif()
if(NOT EXISTS "${REPORT}")
  message(FATAL_ERROR "LayoutFacts did not produce ${REPORT}")
endif()

file(READ "${REPORT}" _json)
string(JSON _schema ERROR_VARIABLE _json_error GET "${_json}" schema_version)
if(_json_error OR NOT _schema STREQUAL "1.0.0")
  message(FATAL_ERROR "Unexpected schema_version: ${_schema}; ${_json_error}")
endif()
string(JSON _facts_length LENGTH "${_json}" facts)
if(NOT _facts_length EQUAL 1)
  message(FATAL_ERROR "Expected one fact, found ${_facts_length}")
endif()
string(JSON _operation GET "${_json}" facts 0 operation)
string(JSON _kind GET "${_json}" facts 0 kind)
string(JSON _file GET "${_json}" facts 0 location file)
string(JSON _line GET "${_json}" facts 0 location line)
string(JSON _column GET "${_json}" facts 0 location column)
string(JSON _bytes GET "${_json}" facts 0 estimated_bytes)
string(JSON _classification GET "${_json}" facts 0 classification)
if(NOT _operation STREQUAL "ttg.convert_layout" OR
   NOT _kind STREQUAL "layout_conversion" OR
   NOT _file STREQUAL "fixture.py" OR
   NOT _line EQUAL 10 OR NOT _column EQUAL 5 OR
   NOT _bytes EQUAL 1024 OR
   NOT _classification STREQUAL "unknown")
  message(FATAL_ERROR "Unexpected LayoutFacts report:\n${_json}")
endif()
string(JSON _artifact_hash GET "${_json}" metadata artifact_hash)
string(LENGTH "${_artifact_hash}" _hash_length)
if(NOT _hash_length EQUAL 64)
  message(FATAL_ERROR "artifact_hash is not a SHA-256: ${_artifact_hash}")
endif()
string(JSON _capture_id GET "${_json}" metadata capture_id)
string(JSON _fact_id GET "${_json}" facts 0 fact_id)
string(LENGTH "${_capture_id}" _capture_id_length)
string(LENGTH "${_fact_id}" _fact_id_length)
string(SUBSTRING "${_capture_id}" 0 8 _capture_prefix)
string(SUBSTRING "${_fact_id}" 0 5 _fact_prefix)
if(NOT _capture_id_length EQUAL 32 OR
   NOT _capture_prefix STREQUAL "capture-" OR
   NOT _fact_id_length EQUAL 29 OR NOT _fact_prefix STREQUAL "fact-")
  message(FATAL_ERROR
    "IDs do not follow PRIME conventions: ${_capture_id}, ${_fact_id}")
endif()

# The pass must fail before writing a schema-invalid capture. This exercises
# the native validation boundary without requiring a GPU.
set(_invalid_report "${REPORT}.invalid")
set(_invalid_ir_output "${IR_OUTPUT}.invalid")
file(REMOVE "${_invalid_report}" "${_invalid_ir_output}")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env ${_environment}
          "${TRITON_OPT}" "${INPUT}"
          "--prime-layout-facts=output=${_invalid_report} stage=ttgir timestamp=not-a-timestamp"
          -o "${_invalid_ir_output}"
  RESULT_VARIABLE _invalid_result
  OUTPUT_VARIABLE _invalid_stdout
  ERROR_VARIABLE _invalid_stderr)
if(_invalid_result EQUAL 0)
  message(FATAL_ERROR "An invalid timestamp was unexpectedly accepted")
endif()
if(EXISTS "${_invalid_report}")
  message(FATAL_ERROR "The rejected capture still produced ${_invalid_report}")
endif()
if(NOT _invalid_stderr MATCHES "timestamp must use UTC RFC 3339 form")
  message(FATAL_ERROR
    "Timestamp rejection did not report the expected diagnostic:\n${_invalid_stderr}")
endif()
