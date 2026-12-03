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

target("rookie_core")
    set_kind("static")
    add_includedirs("src", {public = true})
    add_packages("spdlog")
    add_files("src/**.cpp")
    remove_files("src/app/**.cpp")

target("rookie_tests")
    set_kind("binary")
    add_deps("rookie_core")
    add_includedirs("tests", {public = true})
    add_packages("gtest")
    add_files("tests/**.cpp")
    if has_config("with_libtorch") then
        add_packages("libtorch")
        add_defines("ROOKIE_WITH_LIBTORCH=1")
    end
