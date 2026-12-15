"""List relevant OpenAI model IDs without printing credentials or sending a recording."""
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


def main() -> None:
    """Use the same dotenv loader as transcription. Never echo a rejected credential."""
    load_dotenv(".env")
    try:
        # https://developers.openai.com/api/reference/resources/models/methods/list
        models = OpenAI().models.list()
        names = sorted(m.id for m in models if any(word in m.id for word in ("transcribe", "whisper", "astra")))
    except OpenAIError as error:
        raise SystemExit(f"Model lookup failed ({type(error).__name__}). Check API access and .env.") from None
    print("\n".join(names) or "No matching model IDs returned.")


if __name__ == "__main__":
    main()
