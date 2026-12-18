package("fuzztest")
    set_homepage("https://github.com/google/fuzztest")
    set_description("Fuzz testing framework for C++")
    set_license("Apache-2.0")

    add_urls("https://github.com/google/fuzztest/archive/refs/tags/2026-06-29.tar.gz")
    add_versions("2026.06.29", "f012eb72e85f0601e51495bcb1c9e9d14b92982f58e4643cfc08a534c4eca7a2")

    add_deps("cmake")

    on_load(function (package)
        if not package:is_plat("linux") then
            raise("rookie_llm's fuzztest package currently supports Linux only")
        end

        package:add("syslinks", "dl", "pthread", "m")
    end)

    on_install("linux", function (package)
        io.replace("CMakeLists.txt", "set(CMAKE_CXX_STANDARD 17)",
                   "set(CMAKE_CXX_STANDARD 20)", {plain = true})

        local configs = {
            "-DCMAKE_BUILD_TYPE=Release",
            "-DFUZZTEST_BUILD_TESTING=OFF",
            "-DFUZZTEST_BUILD_FLATBUFFERS=OFF",
            "-DFUZZTEST_FUZZING_MODE=ON",
        }
        local cc = get_config("cc") or package:build_getenv("cc") or "clang"
        local cxx = get_config("cxx") or package:build_getenv("cxx") or "clang++"
        table.insert(configs, "-DCMAKE_C_COMPILER=" .. cc)
        table.insert(configs, "-DCMAKE_CXX_COMPILER=" .. cxx)
        local cxflags = get_config("cxflags")
        if type(cxflags) == "table" then
            cxflags = table.concat(cxflags, " ")
        end
        if cxflags and cxflags ~= "" then
            table.insert(configs, "-DCMAKE_C_FLAGS=" .. cxflags)
            table.insert(configs, "-DCMAKE_CXX_FLAGS=" .. cxflags)
        end
        import("package.tools.cmake").build(package, configs)

        local source = os.curdir()
        local builddir = path.join(source, package:builddir())
        local deps = path.join(builddir, "_deps")
        local include = package:installdir("include")
        local libdir = package:installdir("lib")
        os.mkdir(libdir)
        os.cp(path.join(source, "fuzztest"), include)
        os.cp(path.join(source, "common"), include)
        os.cp(path.join(deps, "abseil-cpp-src", "absl"), include)
        os.cp(path.join(deps, "re2-src", "re2"), include)
        os.cp(path.join(deps, "googletest-src", "googletest", "include", "gtest"), include)
        os.cp(path.join(deps, "googletest-src", "googlemock", "include", "gmock"), include)

        local skip = {
            ["libgtest_main.a"] = true,
            ["libgmock_main.a"] = true,
            ["libfuzztest_llvm_fuzzer_main.a"] = true,
            ["libfuzztest_llvm_fuzzer_wrapper.a"] = true,
        }
        local libs = {}
        for _, file in ipairs(os.files(path.join(builddir, "**.a"))) do
            if not skip[path.filename(file)] then
                table.insert(libs, file)
            end
        end

        local mri = path.join(package:installdir(), "fuzztest.mri")
        local output = assert(io.open(mri, "w"))
        output:write("CREATE " .. path.join(libdir, "libfuzztest.a") .. "\n")
        for _, file in ipairs(libs) do
            output:write("ADDLIB " .. file .. "\n")
        end
        output:write("SAVE\nEND\n")
        output:close()
        os.vrunv("sh", {"-c", "ar -M < '" .. mri .. "'"})
        os.rm(mri)
    end)
