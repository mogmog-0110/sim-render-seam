add_executable(gpu_sim_seam main.cpp)
target_link_libraries(gpu_sim_seam PRIVATE mitiru)
# VRM モデル（assets/research/）を絶対パスで読むため
target_compile_definitions(gpu_sim_seam PRIVATE MITIRU_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
