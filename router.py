"""Student entry point. This file may be edited freely."""

def choose_config(profile, configs, observations):
    """Return one of the supplied config IDs.

    profile has workload features. configs is a mapping of legal IDs to settings.
    observations contains only this run's previously measured candidates.
    The second call, if enabled, must return a different ID.
    """
    raise NotImplementedError("Implement choose_config in router.py")
