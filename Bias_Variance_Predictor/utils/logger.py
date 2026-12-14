"""Logging helper that mirrors messages to stdout and to ``system.log``.

``get_logger`` attaches its handlers only once per logger name, so importing
several modules does not duplicate log lines.
"""
import logging
import sys
import os

def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes INFO+ to stdout and to ``system.log``.

    Handlers are attached only on the first call for a given ``name``, which
    prevents duplicated lines when modules are re-imported.

    Args:
        name: Logger name, typically ``__name__``.

    Returns:
        The configured ``logging.Logger`` instance.

    Side effects:
        Appends to (or creates) ``system.log`` in the project root.
    """
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        # system.log lives in the project root, i.e. two levels above utils/logger.py.
        log_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'system.log')
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
    return logger
