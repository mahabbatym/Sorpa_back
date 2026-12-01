import logging
from pathlib import Path


def log_error(operation, error):
    frame = error.__traceback__
    while frame and frame.tb_next:
        frame = frame.tb_next
    location = f"{Path(frame.tb_frame.f_code.co_filename).name}:{frame.tb_lineno}" if frame else "unknown"
    logging.getLogger("sorpa").warning("%s: %s at %s", operation, type(error).__name__, location)
