cmake_minimum_required(VERSION 3.20)
find_package(ASC REQUIRED)
project(ascendc_cce LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c
        "import importlib.util as u, pathlib, torch; print(torch.utils.cmake_prefix_path); print(pathlib.Path(u.find_spec('torch_npu').origin).parent)"
    OUTPUT_VARIABLE paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" paths "${paths}")
list(GET paths 0 torch_path)
list(GET paths 1 npu_path)
find_package(Torch REQUIRED HINTS "${torch_path}")
add_library(ascendc_cce SHARED grad.asc forward.asc binding.cpp)
set(CCE_TILE_M 256 CACHE STRING "Token rows per mixed group (64, 128 or 256)")
target_compile_definitions(ascendc_cce PRIVATE CCE_TILE_M=${CCE_TILE_M})
target_include_directories(ascendc_cce PRIVATE ${TORCH_INCLUDE_DIRS} ${Python3_INCLUDE_DIRS}
    "${npu_path}/include" "$ENV{ASCEND_HOME_PATH}/include")
target_link_directories(ascendc_cce PRIVATE "${npu_path}/lib" "$ENV{ASCEND_HOME_PATH}/lib64")
target_link_libraries(ascendc_cce PRIVATE ${TORCH_LIBRARIES} torch_npu ascendcl ascendc_runtime)
target_compile_options(ascendc_cce PRIVATE ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>)
