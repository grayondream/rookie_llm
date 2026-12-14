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
    set_description("Build rookie_app with OpenCV image I/O")
option_end()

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
    add_files("src/**.cpp")
    remove_files("src/app/**.cpp")
    if has_config("cpu_simd") and is_arch("x86_64") then
        add_defines("ROOKIE_WITH_CPU_SIMD=1")
        add_files("src/ops/simd/**.cpp", {force = {cxflags = {"-mavx2", "-mfma"}}})
    end

target("rookie_tests")
    set_kind("binary")
    add_deps("rookie_core")
    add_includedirs("tests", {public = true})
    add_packages("gtest")
    add_files("tests/**.cpp")
    if has_config("cpu_simd") and is_arch("x86_64") then
        add_defines("ROOKIE_WITH_CPU_SIMD=1")
    end
    if has_config("with_libtorch") then
        add_packages("libtorch")
        add_defines("ROOKIE_WITH_LIBTORCH=1")
    end

if has_config("with_opencv") then
    target("rookie_app")
        set_kind("binary")
        add_deps("rookie_core")
        add_packages("opencv")
        add_files("src/app/**.cpp")
end
