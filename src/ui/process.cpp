#include "ui/process.h"

#include <cerrno>
#include <sys/wait.h>
#include <unistd.h>

namespace rookie::ui {

common::Result<ProcessOutput> run_process(const std::filesystem::path& executable,
                                          const std::vector<std::string>& arguments) {
    std::error_code error;
    if (!std::filesystem::exists(executable, error)) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "executable not found: " + executable.string());
    }
    int pipe_fds[2]{};
    if (pipe(pipe_fds) != 0) {
        return common::Status::error(common::StatusCode::Internal,
                                     "failed to create process pipe");
    }
    const pid_t child = fork();
    if (child < 0) {
        close(pipe_fds[0]);
        close(pipe_fds[1]);
        return common::Status::error(common::StatusCode::Internal,
                                     "failed to fork process");
    }
    if (child == 0) {
        close(pipe_fds[0]);
        dup2(pipe_fds[1], STDOUT_FILENO);
        dup2(pipe_fds[1], STDERR_FILENO);
        close(pipe_fds[1]);
        std::vector<std::string> storage;
        storage.reserve(arguments.size() + 1U);
        storage.push_back(executable.string());
        for (const std::string& argument : arguments) {
            storage.push_back(argument);
        }
        std::vector<char*> argv;
        argv.reserve(storage.size() + 1U);
        for (std::string& value : storage) {
            argv.push_back(value.data());
        }
        argv.push_back(nullptr);
        execv(executable.string().c_str(), argv.data());
        _exit(127);
    }

    close(pipe_fds[1]);
    ProcessOutput result;
    result.started = true;
    char buffer[4096];
    for (;;) {
        const ssize_t count = read(pipe_fds[0], buffer, sizeof(buffer));
        if (count > 0) {
            result.output.append(buffer, static_cast<std::size_t>(count));
            continue;
        }
        if (count < 0 && errno == EINTR) {
            continue;
        }
        break;
    }
    close(pipe_fds[0]);
    int status = 0;
    for (;;) {
        const pid_t waited = waitpid(child, &status, 0);
        if (waited < 0 && errno == EINTR) {
            continue;
        }
        if (waited < 0) {
            return common::Status::error(common::StatusCode::Internal,
                                         "failed to wait for process");
        }
        break;
    }
    if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.exit_code = 128 + WTERMSIG(status);
    }
    return result;
}

std::string last_non_empty_line(const std::string& text) {
    const std::size_t end = text.find_last_not_of(" \t\r\n");
    if (end == std::string::npos) {
        return {};
    }
    const std::size_t begin = text.rfind('\n', end);
    if (begin == std::string::npos) {
        return text.substr(0, end + 1U);
    }
    return text.substr(begin + 1U, end - begin);
}

}
