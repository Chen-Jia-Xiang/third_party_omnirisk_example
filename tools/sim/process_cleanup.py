"""Stop only owned process trees, including ROS children in separate sessions."""
import signal
import psutil


def stop_process_trees(children, interrupt_timeout=12., terminate_timeout=4., kill_timeout=3.):
    # psutil.Process retains PID + creation time to protect against PID reuse.
    owned = set()
    roots = []
    errors = []
    for name, child in children:
        try:
            root = psutil.Process(child.pid)
            roots.append((name, root))
            owned.add(root)
            owned.update(root.children(recursive=True))
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            errors.append(f'{name}: {exc}')

    def live(process):
        try:
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    def send(process, sig):
        try:
            process.send_signal(sig)
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            errors.append(f'pid {process.pid}: {exc}')

    # Allow roslaunch to stop nodes and rosbag to close its file normally.
    for _, root in reversed(roots):
        send(root, signal.SIGINT)
    _, alive = psutil.wait_procs(list(owned), timeout=interrupt_timeout)
    for sig, timeout in ((signal.SIGTERM, terminate_timeout), (signal.SIGKILL, kill_timeout)):
        remaining = {p for p in alive if live(p)}
        # Include children forked during the graceful shutdown window.
        for process in list(remaining):
            try:
                remaining.update(process.children(recursive=True))
            except psutil.NoSuchProcess:
                pass
        owned.update(remaining)
        for process in remaining:
            send(process, sig)
        _, alive = psutil.wait_procs(list(remaining), timeout=timeout)
    for _, child in children:
        child.poll()  # Reap our direct children / populate returncode.
    return {'remaining_pids': sorted(p.pid for p in owned if live(p)), 'errors': errors}
