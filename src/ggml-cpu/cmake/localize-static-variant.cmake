# Localize all defined global/weak symbols in a partially linked ELF object
# except ggml_backend_init and ggml_backend_score (renamed per variant).
#
# Renaming defined symbols before localizing also makes ELF COMDAT group
# signature symbols unique per variant, preventing cross-variant COMDAT
# discarding when variants are compiled with different -march flags.
#
# Required -D variables:
#   VARIANT_SYM  - C identifier for the variant (e.g. haswell, armv8_2_1)
#   VARIANT_LIB  - path to libggml-cpu-<tag>.a
#   RAW_OBJ      - intermediate relocatable object path
#   OUT_OBJ      - final localized object path
#   LD_BIN       - path to GNU ld
#   NM_BIN       - path to GNU nm
#   OBJCOPY_BIN  - path to GNU objcopy

set(sym_init  "ggml_backend_cpu_${VARIANT_SYM}_init")
set(sym_score "ggml_backend_cpu_${VARIANT_SYM}_score")

execute_process(
    COMMAND "${LD_BIN}" -r --whole-archive "${VARIANT_LIB}" -o "${RAW_OBJ}"
    RESULT_VARIABLE _rc
)
if (NOT _rc EQUAL 0)
    message(FATAL_ERROR "ld -r failed for variant ${VARIANT_SYM} (rc=${_rc})")
endif()

execute_process(
    COMMAND "${NM_BIN}" --defined-only -g -P "${RAW_OBJ}"
    OUTPUT_VARIABLE _nm_out
    RESULT_VARIABLE _rc
)
if (NOT _rc EQUAL 0)
    message(FATAL_ERROR "nm failed for variant ${VARIANT_SYM} (rc=${_rc})")
endif()

set(_redef_file "${OUT_OBJ}.redef")
set(_keep_file  "${OUT_OBJ}.keep")

set(_redef_content "ggml_backend_init ${sym_init}\nggml_backend_score ${sym_score}\n")
string(REPLACE "\n" ";" _nm_lines "${_nm_out}")
set(_seen "")
foreach (_line IN LISTS _nm_lines)
    if (_line STREQUAL "")
        continue()
    endif()
    # POSIX nm format: "<name> <type> [value [size]]"
    string(REGEX MATCH "^([^ ]+) " _match "${_line}")
    if (NOT CMAKE_MATCH_1)
        continue()
    endif()
    set(_sym "${CMAKE_MATCH_1}")
    if (_sym STREQUAL "ggml_backend_init" OR _sym STREQUAL "ggml_backend_score")
        continue()
    endif()
    string(APPEND _redef_content "${_sym} __ggml_cpu_${VARIANT_SYM}__${_sym}\n")
endforeach()

file(WRITE "${_redef_file}" "${_redef_content}")
file(WRITE "${_keep_file}"  "${sym_init}\n${sym_score}\n")

execute_process(
    COMMAND "${OBJCOPY_BIN}"
        "--remove-section=.group"
        "--redefine-syms=${_redef_file}"
        "--keep-global-symbols=${_keep_file}"
        "${RAW_OBJ}" "${OUT_OBJ}"
    RESULT_VARIABLE _rc
)
if (NOT _rc EQUAL 0)
    message(FATAL_ERROR "objcopy failed for variant ${VARIANT_SYM} (rc=${_rc})")
endif()
