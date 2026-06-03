cmake_minimum_required(VERSION 3.10)
project(yolov10_c_vlc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# mxVision 带的 OpenCV 用旧 ABI 编译, 必须匹配
add_compile_definitions(ENABLE_DVPP_INTERFACE)
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)

# acllite 依赖 libmedia_mini.so (板端不存在, 但我们不用 CameraCapture 功能)
# --allow-shlib-undefined 允许共享库中未解析的符号
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--allow-shlib-undefined")

# ============================================================
# 板端路径 (Atlas 200 DK → Ascend310B4)
# ============================================================
set(ASCEND_TOOLKIT "/usr/local/Ascend/ascend-toolkit/latest")
set(ACLLITE_SRC    "/usr/local/samples/cplusplus/common/acllite")
set(MXVISION       "/usr/local/Ascend/mxVision-5.0.RC3/opensource")

# ----- 头文件 -----
include_directories(
    ${ASCEND_TOOLKIT}/include
    ${ACLLITE_SRC}/include
    ${MXVISION}/include/opencv4
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# ----- 库目录 -----
link_directories(
    ${ASCEND_TOOLKIT}/lib64
    ${ASCEND_TOOLKIT}/opp/built-in/op_impl/ai_core/tdt/bs1_tdt_soc
    ${ACLLITE_SRC}/out/aarch64
    ${MXVISION}/lib
)

# ============================================================
# 可执行文件
# ============================================================
add_executable(yolov10_camera
    src/main.cpp
    src/yolov10_detector.cpp
    src/mjpeg_server.cpp
)

target_link_libraries(yolov10_camera
    ascendcl
    acllite
    opencv_world
    pthread
    dl
    rt
)
