#include "subprocess.hpp"

#include <cerrno>
#include <csignal>
#include <cstdint>

#include <sys/eventfd.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace umsh::tools::benchmark {
namespace {

volatile sig_atomic_t active_child_process_group = -1;

void forward_signal_to_child(int signal_number) {
    const auto process_group = static_cast<pid_t>(active_child_process_group);
    if (process_group > 0) {
        (void)kill(-process_group, SIGKILL);
    }
    _exit(128 + signal_number);
}

}  // namespace

int run_interruptible_process(const std::vector<std::string>& arguments) {
    if (arguments.empty() || arguments.front().empty() || arguments.front().front() != '/') {
        errno = EINVAL;
        return -1;
    }

    std::vector<char*> argv;
    argv.reserve(arguments.size() + 1);
    for (const auto& argument : arguments) {
        argv.push_back(const_cast<char*>(argument.c_str()));
    }
    argv.push_back(nullptr);

    sigset_t handled_signals;
    sigemptyset(&handled_signals);
    sigaddset(&handled_signals, SIGINT);
    sigaddset(&handled_signals, SIGTERM);

    sigset_t previous_mask;
    if (sigprocmask(SIG_BLOCK, &handled_signals, &previous_mask) != 0) {
        return -1;
    }

    struct sigaction action {};
    action.sa_handler = forward_signal_to_child;
    action.sa_mask = handled_signals;

    struct sigaction previous_sigint {};
    struct sigaction previous_sigterm {};
    if (sigaction(SIGINT, &action, &previous_sigint) != 0) {
        const int saved_errno = errno;
        (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
        errno = saved_errno;
        return -1;
    }
    if (sigaction(SIGTERM, &action, &previous_sigterm) != 0) {
        const int saved_errno = errno;
        (void)sigaction(SIGINT, &previous_sigint, nullptr);
        (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
        errno = saved_errno;
        return -1;
    }

    active_child_process_group = -1;

    const int handshake = eventfd(0, EFD_CLOEXEC);
    if (handshake < 0) {
        const int saved_errno = errno;
        (void)sigaction(SIGTERM, &previous_sigterm, nullptr);
        (void)sigaction(SIGINT, &previous_sigint, nullptr);
        (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
        errno = saved_errno;
        return -1;
    }

    const pid_t parent = getpid();
    const pid_t child = fork();
    if (child == 0) {
        struct sigaction default_action {};
        default_action.sa_handler = SIG_DFL;
        sigemptyset(&default_action.sa_mask);
        (void)sigaction(SIGINT, &default_action, nullptr);
        (void)sigaction(SIGTERM, &default_action, nullptr);
        (void)setpgid(0, 0);
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) {
            _exit(126);
        }

        std::uint64_t ready = 0;
        ssize_t read_result;
        do {
            read_result = read(handshake, &ready, sizeof(ready));
        } while (read_result < 0 && errno == EINTR);
        (void)close(handshake);
        if (read_result != sizeof(ready) || ready != 1) {
            _exit(126);
        }

        (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
        execv(argv[0], argv.data());
        _exit(127);
    }

    if (child < 0) {
        const int saved_errno = errno;
        (void)close(handshake);
        (void)sigaction(SIGTERM, &previous_sigterm, nullptr);
        (void)sigaction(SIGINT, &previous_sigint, nullptr);
        (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
        errno = saved_errno;
        return -1;
    }

    active_child_process_group = static_cast<sig_atomic_t>(child);
    if (setpgid(child, child) != 0) {
        const int setpgid_errno = errno;
        if (getpgid(child) != child) {
            (void)close(handshake);
            (void)kill(child, SIGKILL);
            (void)waitpid(child, nullptr, 0);
            active_child_process_group = -1;
            (void)sigaction(SIGTERM, &previous_sigterm, nullptr);
            (void)sigaction(SIGINT, &previous_sigint, nullptr);
            (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
            errno = setpgid_errno;
            return -1;
        }
    }

    const std::uint64_t ready = 1;
    ssize_t write_result;
    do {
        write_result = write(handshake, &ready, sizeof(ready));
    } while (write_result < 0 && errno == EINTR);
    const int handshake_errno = errno;
    (void)close(handshake);
    if (write_result != sizeof(ready)) {
        (void)kill(-child, SIGKILL);
        (void)waitpid(child, nullptr, 0);
        active_child_process_group = -1;
        (void)sigaction(SIGTERM, &previous_sigterm, nullptr);
        (void)sigaction(SIGINT, &previous_sigint, nullptr);
        (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);
        errno = write_result < 0 ? handshake_errno : EIO;
        return -1;
    }

    (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);

    int status = 0;
    pid_t wait_result;
    do {
        wait_result = waitpid(child, &status, 0);
    } while (wait_result < 0 && errno == EINTR);

    const int saved_errno = errno;
    (void)sigprocmask(SIG_BLOCK, &handled_signals, nullptr);
    active_child_process_group = -1;
    (void)sigaction(SIGTERM, &previous_sigterm, nullptr);
    (void)sigaction(SIGINT, &previous_sigint, nullptr);
    (void)sigprocmask(SIG_SETMASK, &previous_mask, nullptr);

    if (wait_result < 0) {
        errno = saved_errno;
        return -1;
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return -1;
}

}  // namespace umsh::tools::benchmark
