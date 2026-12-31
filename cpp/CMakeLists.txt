cmake_minimum_required(VERSION 3.16)
project(jabr_cpp VERSION 0.1.0 LANGUAGES CXX)

# Header-only C++17 bindings to Jabr's native Zig library (libjabr).
add_library(jabr INTERFACE)
add_library(jabr::jabr ALIAS jabr)
target_include_directories(jabr INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(jabr INTERFACE cxx_std_17)
if (NOT WIN32 AND NOT APPLE)
  target_link_libraries(jabr INTERFACE ${CMAKE_DL_LIBS})
endif ()

option(JABR_BUILD_EXAMPLES "Build the Jabr C++ examples" ON)
option(JABR_BUILD_TESTS "Build the Jabr C++ tests" ON)

if (JABR_BUILD_EXAMPLES)
  add_executable(jabr_cpp_example examples/usage.cpp)
  target_link_libraries(jabr_cpp_example PRIVATE jabr::jabr)
endif ()

if (JABR_BUILD_TESTS)
  enable_testing()
  add_executable(jabr_cpp_test tests/test_jabr.cpp)
  find_package(Threads REQUIRED)
  target_link_libraries(jabr_cpp_test PRIVATE jabr::jabr Threads::Threads)
  add_test(NAME jabr_cpp_test COMMAND jabr_cpp_test)
endif ()

include(GNUInstallDirs)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS jabr EXPORT jabrTargets)
install(EXPORT jabrTargets NAMESPACE jabr:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/jabr)
