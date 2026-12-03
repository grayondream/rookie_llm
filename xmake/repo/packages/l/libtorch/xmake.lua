package("libtorch")
    set_homepage("https://pytorch.org/")
    set_description("PyTorch C++ (LibTorch) prebuilt CPU distribution.")
    set_license("BSD-3-Clause")

    add_urls("https://download.pytorch.org/libtorch/cpu/"
             .. "libtorch-cxx11-abi-shared-with-deps-$(version)+cpu.zip")
    add_versions("2.5.0", "848ae52a422bf0bf94fd2ba2b048bb6c3e416f385cef390640760bd0baf7a40e")

    on_load(function (package)
        if not package:is_plat("linux") then
            raise("rookie_llm's prebuilt libtorch package currently supports Linux only")
        end

        package:add("includedirs", "include")
        package:add("includedirs", "include/torch/csrc/api/include")
        package:add("linkdirs", package:installdir("lib"))
        package:add("rpathdirs", package:installdir("lib"))
        package:add("links", "torch", "torch_cpu", "c10")
        package:add("syslinks", "pthread", "dl", "m")

        if package:is_plat("linux") then
            local libdir = package:installdir("lib")
            for _, name in ipairs({"torch", "torch_cpu", "c10"}) do
                package:add("ldflags",
                    "-Wl,--no-as-needed," .. path.join(libdir, "lib" .. name .. ".so"))
            end
        end
    end)

    on_install("linux", function (package)
        local source = os.isdir("libtorch") and "libtorch" or "."
        os.cp(path.join(source, "*"), package:installdir())

        for _, name in ipairs({
            "libgtest.a", "libgtest_main.a",
            "libgmock.a", "libgmock_main.a",
            "libbenchmark.a", "libbenchmark_main.a"
        }) do
            os.rm(path.join(package:installdir(), "lib", name))
        end
    end)
