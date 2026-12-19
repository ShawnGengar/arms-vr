cmake_minimum_required(VERSION 3.25)
project(arms_vr LANGUAGES CXX)

if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "arms-vr targets Windows x64 only")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ARMSVR_WITH_OPENXR "Build the OpenXR backend (uses vendored headers + dynamic runtime loader)" ON)

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
else()
  add_compile_options(-Wall -Wextra)
endif()
if(MINGW)
  add_link_options(-static)  # no dependency on the toolchain's libc++/libunwind DLLs
endif()

# Every module includes headers as "core/guest.h", "vr/xr_math.h", ...
include_directories(${PROJECT_SOURCE_DIR})

# Guest CPU state and flat guest address space.
add_library(armsvr_core STATIC core/guest_memory.cpp)

# ELF loader, HLE thunk table, dispatcher, rt:: support for recompiled code, nn:: service stubs.
add_library(armsvr_runtime STATIC
  runtime/hle.cpp
  runtime/dispatch.cpp
  runtime/rt.cpp
  runtime/loader.cpp
  runtime/nn_os.cpp
  runtime/nn_mem.cpp
  runtime/nn_err.cpp
  runtime/libc.cpp
  runtime/printf.cpp
  runtime/nn_ldn.cpp
  runtime/nn_time.cpp
  runtime/nn_oe.cpp
  runtime/nn_diag.cpp
  runtime/nn_fs.cpp
  runtime/nn_os_thread.cpp
  runtime/nn_os_sync.cpp
  runtime/nn_nifm.cpp
  runtime/nn_account.cpp
  runtime/nn_swkbd.cpp
  runtime/nn_util.cpp
  runtime/nn_audio.cpp
  runtime/nn_neutral.cpp
  runtime/nn_hid.cpp
  runtime/desktop_input.cpp
  runtime/host_settings.cpp
  runtime/icon_remap.cpp
  runtime/switch_extract.cpp)
target_link_libraries(armsvr_runtime PUBLIC armsvr_core ole32 bcrypt)

# Output of src/tools/recomp/recomp.py (falls back to an empty table if it has not run yet).
file(GLOB ARMSVR_RECOMP_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/recomp/generated/*.cpp)
if(NOT ARMSVR_RECOMP_SOURCES)
  set(ARMSVR_RECOMP_SOURCES recomp/recompiled_empty.cpp)
endif()
# Separate static library: its objects depend only on recomp/rt*.h and core/guest.h, so edits under
# src/runtime/ never recompile it. Measured on the full slice (84 shards, 8 cores): -O0 ~3.7 s per shard
# (~40 s total, 7 MB objects), -O1 ~41 s per shard (~8 min total, 2.6 MB objects) but faster to run.
set(ARMSVR_RECOMP_OPT "-O0" CACHE STRING "Optimisation flag for the generated code (-O0 for bring-up, -O1 for play)")
add_library(armsvr_recomp STATIC ${ARMSVR_RECOMP_SOURCES})
target_link_libraries(armsvr_recomp PUBLIC armsvr_runtime)
if(NOT MSVC)
  target_compile_options(armsvr_recomp PRIVATE -w ${ARMSVR_RECOMP_OPT})
endif()

# nvn shim (the 477 NVN procs) on a Vulkan backend. Vulkan comes from the driver's vulkan-1.dll at run
# time (gfx/vk/vk_api.*); only the vendored Khronos headers are needed to build.
add_library(armsvr_nvn STATIC
  gfx/nvn/nvn_shim.cpp
  gfx/nvn/nv_vi.cpp
  gfx/nvn/nvn_core.cpp
  gfx/nvn/nvn_state.cpp
  gfx/nvn/block_linear.cpp
  gfx/shader/maxwell_decode.cpp
  gfx/shader/spirv_builder.cpp
  gfx/shader/maxwell_to_spirv.cpp
  gfx/vk/vk_api.cpp
  gfx/vk/vk_context.cpp
  gfx/vk/desktop_window.cpp)
target_include_directories(armsvr_nvn PUBLIC ${PROJECT_SOURCE_DIR}/third_party/vulkan-headers/include)
target_compile_definitions(armsvr_nvn PUBLIC VK_NO_PROTOTYPES VK_USE_PLATFORM_WIN32_KHR)
target_link_libraries(armsvr_nvn PUBLIC armsvr_runtime user32 gdi32)
if(NOT MSVC)
  target_compile_options(armsvr_nvn PRIVATE -Wno-missing-field-initializers)  # Vulkan idiom: VkFoo f{VK_STRUCTURE_TYPE_FOO};
endif()

# VR: math, motion conversion, game hooks, XR runtime (null or OpenXR).
add_library(armsvr_vr STATIC
  vr/xr_math.cpp
  vr/motion.cpp
  vr/game_hooks.cpp
  vr/xr_null.cpp)
target_link_libraries(armsvr_vr PUBLIC armsvr_runtime armsvr_nvn)
if(NOT MSVC)
  target_compile_options(armsvr_vr PRIVATE -Wno-missing-field-initializers)
endif()
if(ARMSVR_WITH_OPENXR)
  target_sources(armsvr_vr PRIVATE
    vr/xr_api.cpp
    vr/xr_openxr.cpp
    vr/vr_present.cpp)
  target_include_directories(armsvr_vr PUBLIC ${PROJECT_SOURCE_DIR}/third_party/openxr-headers/include)
  target_link_libraries(armsvr_vr PUBLIC advapi32)
  target_compile_definitions(armsvr_vr PUBLIC
    ARMSVR_WITH_OPENXR=1
    XR_NO_PROTOTYPES
    XR_USE_PLATFORM_WIN32
    XR_USE_GRAPHICS_API_VULKAN)
endif()

add_executable(arms_vr app/main.cpp app/launcher.cpp app/launcher_i18n.cpp)
add_executable(shader_check tools/shader_check.cpp)
target_link_libraries(shader_check PRIVATE armsvr_nvn)
target_link_libraries(arms_vr PRIVATE armsvr_recomp armsvr_vr armsvr_nvn comctl32 comdlg32 dwmapi winmm)

enable_testing()
set(ARMSVR_MAIN_ELF "${PROJECT_SOURCE_DIR}/../extracted/exefs/main.elf" CACHE FILEPATH "main.elf used by the loader test (skipped if missing)")
foreach(t vr_math_test runtime_test os_sync_test gfx_test)
  add_executable(${t} tests/${t}.cpp)
  target_link_libraries(${t} PRIVATE armsvr_vr armsvr_nvn)
  target_compile_definitions(${t} PRIVATE ARMSVR_MAIN_ELF="${ARMSVR_MAIN_ELF}")
  add_test(NAME ${t} COMMAND ${t})
endforeach()
target_sources(runtime_test PRIVATE app/launcher_i18n.cpp)
