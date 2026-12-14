"""Regex tier of the log-classification pipeline.

Matches a log message against a fixed table of patterns covering the log
formats known to be machine-generated (user actions, backups, reboots, disk
cleanup, ...) and returns the matching label. Returning None means "no rule
applies", which is what makes classify.py fall back to the BERT tier.

Runnable standalone with "python processor_regex.py".
"""
import re
def classify_with_regex(log_message):
    """Return the label of the first pattern that matches log_message, or None when
    no pattern matches (the caller then falls back to the BERT tier).
    """
    # Ordered table of known log formats: the first match wins, so the more
    # specific patterns are listed first.
    regex_patterns = {
        r"User User\d+ logged (in|out).": "User Action",
        r"Backup (started|ended) at .*": "System Notification",
        r"Backup completed successfully.": "System Notification",
        r"System updated to version .*": "System Notification",
        r"File .* uploaded successfully by user .*": "System Notification",
        r"Disk cleanup completed successfully.": "System Notification",
        r"System reboot initiated by user .*": "System Notification",
        r"Account with ID .* created by .*": "User Action"
    }
    for pattern, label in regex_patterns.items():
        if re.search(pattern, log_message):
            return label
    # None signals "no rule applies" to the caller; it does not mean a failed match.
    return None

if __name__ == "__main__":
    print(classify_with_regex("Backup completed successfully."))
    print(classify_with_regex("Account with ID 1234 created by User1."))
    print(classify_with_regex("Hey Bro, chill ya!"))


