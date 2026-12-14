"""Three-tier log classification pipeline for the NLP log-classification demo.

Each log line is routed to the cheapest tier that can label it: LegacyCRM logs
go straight to the Groq LLM tier, every other source is tried with the regex
tier first and falls back to the BERT embedding classifier when no regex
matches.

Used by server.py (the FastAPI upload endpoint) and runnable on its own with
"python classify.py", which classifies test.csv and writes output.csv.
"""
from processor_regex import classify_with_regex
from processor_bert import classify_with_bert
from processor_llm import classify_with_llm

def classify(logs):
    """Classify a batch of (source, log_message) pairs and return the labels in the
    same order.
    """
    labels = []
    for source, log_msg in logs:
        label = classify_log(source, log_msg)
        labels.append(label)
    return labels


def classify_log(source, log_msg):
    """Return the label for a single log line, picking the tier from the source:
    LegacyCRM goes to the LLM, everything else tries regex and then BERT.
    """
    # LegacyCRM lines are free-text and unpredictable, so they skip regex and BERT.
    if source == "LegacyCRM":
        label = classify_with_llm(log_msg)
    else:
        label = classify_with_regex(log_msg)
        if not label:
            label = classify_with_bert(log_msg)
    return label

def classify_csv(input_file):
    """Read a CSV containing source/log_message columns, add a target_label column,
    write it to output.csv and return that path.
    """
    # Imported here so the rest of the module can be used without pandas installed.
    import pandas as pd
    df = pd.read_csv(input_file)
    df["target_label"] = classify(list(zip(df["source"], df["log_message"])))
    output_file = "output.csv"
    df.to_csv(output_file, index=False)

    return output_file

if __name__ == '__main__':
    classify_csv("test.csv")
    # Commented-out manual smoke test: one example per source, with its expected tier.
    # logs = [
    #     ("ModernCRM", "IP 192.168.133.114 blocked due to potential attack"),
    #     ("BillingSystem", "User 12345 logged in."),
    #     ("AnalyticsEngine", "File data_6957.csv uploaded successfully by user User265."),
    #     ("AnalyticsEngine", "Backup completed successfully."),
    #     ("ModernHR", "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1 RCODE  200 len: 1583 time: 0.1878400"),
    #     ("ModernHR", "Admin access escalation detected for user 9429"),
    #     ("LegacyCRM", "Case escalation for ticket ID 7324 failed because the assigned support agent is no longer active."),
    #     ("LegacyCRM", "Invoice generation process aborted for order ID 8910 due to invalid tax calculation module."),
    #     ("LegacyCRM", "The 'BulkEmailSender' feature is no longer supported. Use 'EmailCampaignManager' for improved functionality."),
    #     ("LegacyCRM", " The 'ReportGenerator' module will be retired in version 4.0. Please migrate to the 'AdvancedAnalyticsSuite' by Dec 2025")
    # ]
    # labels = classify(logs)
    #
    # for log, label in zip(logs, labels):
    #     print(log[0], "->", label)


