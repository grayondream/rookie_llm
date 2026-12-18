set_languages("c++20")
add_rules("mode.debug", "mode.release")
set_warnings("all", "extra", "pedantic")
set_encodings("utf-8")
set_rundir("$(projectdir)")

add_repositories("rookie-repo xmake/repo")

add_requires("spdlog v1.17.0", {configs = {header_only = true}})
add_requires("gtest v1.17.0")

option("with_libtorch")
    set_default(true)
    set_showmenu(true)
    set_description("Link LibTorch into rookie_tests (validation only)")
option_end()

if has_config("with_libtorch") then
    add_requires("libtorch")
end

option("cpu_simd")
    set_default(true)
    set_showmenu(true)
    set_description("Enable runtime-dispatched CPU SIMD kernels")
option_end()

option("with_opencv")
    set_default(true)
    set_showmenu(true)
    set_description("Build rookie_infer and rookie_app with OpenCV image I/O")
option_end()

option("with_ui")
    set_default(true)
    set_showmenu(true)
    set_description("Build rookie_ui node graph editor with Dear ImGui and SDL2")
option_end()

option("with_fuzztest")
    set_default(false)
    set_showmenu(true)
    set_description("Build rookie_fuzz targets with Google FuzzTest and Clang")
option_end()

if has_config("with_fuzztest") then
    add_requires("fuzztest 2026.06.29")
end

if has_config("with_ui") and has_config("with_opencv") then
    add_requires("imgui v1.92.9", {configs = {
        sdl2 = true,
        sdl2_renderer = true,
        no_demo_windows = true,
    }})
    add_requires("libsdl2 >=2.0.17")
end

if has_config("with_opencv") then
    add_requires("opencv 4.14.0", {configs = {
        shared = false,
        bundled = true,
        eigen = false,
        ffmpeg = false,
        gstreamer = false,
        gtk = false,
        ipp = false,
        halide = false,
        vulkan = false,
        jasper = false,
        openjpeg = false,
        jpeg = true,
        webp = false,
        openexr = false,
        opengl = false,
        png = true,
        tbb = false,
        openmp = false,
        tiff = false,
        itt = false,
        protobuf = false,
        quirc = false,
        obsensor = false,
        cuda = false,
    }})
end

target("rookie_core")
    set_kind("static")
    add_includedirs("src", {public = true})
    add_packages("spdlog")
    add_cxflags("-fPIC")
    add_files("src/**.cpp")
    remove_files("src/app/**.cpp", "src/ui/**.cpp", "src/infer/**.cpp")
    if has_config("cpu_simd") and is_arch("x86_64") then
        add_defines("ROOKIE_WITH_CPU_SIMD=1")
        add_files("src/ops/simd/**.cpp", {force = {cxflags = {"-mavx2", "-mfma"}}})
    end

target("rookie_ui_logic")
    set_kind("static")
    add_includedirs("src", {public = true})
    add_files("src/ui/*.cpp")

target("rookie_tests")
    set_kind("binary")
    add_deps("rookie_core", "rookie_ui_logic")
    add_includedirs("tests", {public = true})
    add_packages("gtest")
    add_syslinks("dl")
    add_files("tests/**.cpp")
    remove_files("tests/fuzz/**.cpp")
    if has_config("with_opencv") then
        add_deps("rookie_infer")
    else
        remove_files("tests/unit/infer/*.cpp")
    end
    if has_config("cpu_simd") and is_arch("x86_64") then
        add_defines("ROOKIE_WITH_CPU_SIMD=1")
    end
    if has_config("with_libtorch") then
        add_packages("libtorch")
        add_defines("ROOKIE_WITH_LIBTORCH=1")
    end

if has_config("with_opencv") then
    target("rookie_infer")
        set_kind("shared")
        add_deps("rookie_core")
        add_includedirs("src", {public = true})
        add_packages("opencv")
        add_files("src/infer/**.cpp")

    target("rookie_app")
        set_kind("binary")
        add_deps("rookie_infer")
        add_includedirs("src")
        add_files("src/app/**.cpp")
end

if has_config("with_ui") and has_config("with_opencv") then
    target("rookie_ui")
        set_kind("binary")
        add_deps("rookie_ui_logic")
        add_deps("rookie_infer", {links = false})
        add_packages("imgui", "libsdl2", "opencv")
        add_syslinks("dl")
        add_defines("SDL_MAIN_HANDLED")
        add_files("src/ui/gui/*.cpp")
end

if has_config("with_fuzztest") then
    target("rookie_fuzz")
        set_kind("binary")
        add_includedirs("src")
        add_packages("fuzztest")
        add_syslinks("dl", "pthread", "m")
        add_files("tests/fuzz/*.cpp",
                  "src/io/weight_file.cpp",
                  "src/io/image.cpp",
                  "src/tensor/tensor.cpp",
                  "src/common/status.cpp")
        on_config(function (target)
            if not target:has_tool("cxx", "clang", "clangxx") then
                raise("rookie_fuzz requires Clang; configure with --cc=clang --cxx=clang++")
            end
            target:add("cxflags",
                       "-g",
                       "-DFUZZING_BUILD_MODE_UNSAFE_FOR_PRODUCTION",
                       "-UNDEBUG",
                       "-fsanitize=address",
                       "-DADDRESS_SANITIZER",
                       "-fsanitize-coverage=inline-8bit-counters",
                       "-fsanitize-coverage=trace-cmp")
            target:add("ldflags", "-fsanitize=address")
        end)
end
