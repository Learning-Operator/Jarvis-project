try:
    import av
    original_av_open = av.open

    def safe_av_open(*args, **kwargs):
        kwargs.pop("metadata_errors", None)
        return original_av_open(*args, **kwargs)

    av.open = safe_av_open
except Exception:
    pass
