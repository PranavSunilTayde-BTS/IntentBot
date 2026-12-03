
def detect_intent(text: str) -> str:
    text = text.lower().strip()

    if not text:
        return "UNKNOWN"

    # Negative responses first
    negative = [
        "not interested",
        "don't want",
        "do not want",
        "no loan",
        "nahi chahiye",
        "interested nahi",
        "loan nahi chahiye",
        "no thank you",
    ]

    if any(phrase in text for phrase in negative):
        return "NOT_INTERESTED"

    callback = [
        "call later",
        "call me later",
        "baad mein call",
        "busy right now",
        "later",
    ]

    if any(phrase in text for phrase in callback):
        return "CALLBACK_REQUESTED"

    more_info = [
        "not sure",
        "maybe",
        "tell me more",
        "more information",
        "interest rate",
        "what is the rate",
    ]

    if any(phrase in text for phrase in more_info):
        return "NEED_MORE_INFO"

    positive = [
        "yes",
        "haan",
        "ji haan",
        "interested",
        "loan chahiye",
        "i want a loan",
        "sure",
    ]

    if any(phrase in text for phrase in positive):
        return "INTERESTED"

    return "UNKNOWN"


def get_response(intent: str) -> str:

    responses = {
        "INTERESTED":
            "बहुत अच्छा! हमारी टीम आपसे personal loan की details share करने के लिए संपर्क करेगी। धन्यवाद!",

        "NOT_INTERESTED":
            "कोई बात नहीं। आपका समय देने के लिए धन्यवाद। आपका दिन शुभ हो!",

        "CALLBACK_REQUESTED":
            "बिल्कुल। हमारी टीम आपसे बाद में संपर्क करेगी। धन्यवाद!",

        "NEED_MORE_INFO":
            "ज़रूर! हमारी टीम आपको personal loan की details और available offers समझाएगी।",

        "UNKNOWN":
            "माफ़ कीजिए, मैं आपकी बात समझ नहीं पाया। क्या आप personal loan में interested हैं?"
    }

    return responses.get(intent, responses["UNKNOWN"])
