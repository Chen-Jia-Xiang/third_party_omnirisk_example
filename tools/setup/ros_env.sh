if [[ -n ${SUNRAY_SETUP_BASH:-} ]]; then
    source "$SUNRAY_SETUP_BASH" || return 1
elif ! rospack find sunray_omnirisk_example >/dev/null 2>&1; then
    workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    while [[ $workspace != / && ! -f $workspace/devel/setup.bash ]]; do
        workspace="$(dirname "$workspace")"
    done
    if [[ ! -f $workspace/devel/setup.bash ]]; then
        printf '%s\n' 'Source the Sunray catkin overlay or set SUNRAY_SETUP_BASH.' >&2
        return 1
    fi
    source "$workspace/devel/setup.bash" || return 1
fi
rospack find sunray_omnirisk_example >/dev/null
