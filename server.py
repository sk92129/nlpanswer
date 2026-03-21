import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import stanza


# Suppress noisy stanza logs unless necessary.
logging.getLogger("stanza").setLevel(logging.WARNING)


def build_sentence_results(doc):
    """Builds a JSON-serializable list of sentence-level NLP results."""
    sentence_results = []

    for sentence_index, sentence in enumerate(doc.sentences, start=1):
        words = sentence.words
        tokens = []

        for word in words:
            head_text = words[word.head - 1].text if word.head > 0 else "root"
            tokens.append(
                {
                    "text": word.text,
                    "lemma": word.lemma,
                    "pos": word.pos,
                    "dependency": word.deprel,
                    "head": head_text,
                }
            )

        sentence_results.append(
            {
                "sentence_index": sentence_index,
                "sentence_text": " ".join(token.text for token in sentence.tokens),
                "tokens": tokens,
            }
        )

    return sentence_results


def extract_input_payload(body, content_type):
    """Extracts text + language from request body."""
    if not body:
        raise ValueError("Request body must contain JSON with 'text' and 'language'.")

    if "application/json" not in content_type:
        raise ValueError("Content-Type must be application/json.")

    try:
        payload = json.loads(body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON body: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object containing 'text' and 'language'.")

    text = payload.get("text")
    language = payload.get("language", payload.get("lang"))

    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' must be a non-empty string.")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("'language' must be a non-empty string (for example: 'en').")

    return {"text": text.strip(), "language": language.strip().lower()}


class NLPHandler(BaseHTTPRequestHandler):
    pipelines = {}
    pipelines_lock = threading.Lock()

    @classmethod
    def get_pipeline(cls, language):
        if language in cls.pipelines:
            return cls.pipelines[language]

        with cls.pipelines_lock:
            if language in cls.pipelines:
                return cls.pipelines[language]
            cls.pipelines[language] = stanza.Pipeline(
                lang=language, processors="tokenize,mwt,pos,lemma,depparse,ner"
            )
            return cls.pipelines[language]

    def _send_json(self, status_code, payload):
        response = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def do_POST(self):
        if self.path != "/message":
            self._send_json(404, {"error": "Not found. Use POST /message."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        body = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "")

        try:
            payload = extract_input_payload(body, content_type)
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        try:
            nlp = self.get_pipeline(payload["language"])
            doc = nlp(payload["text"])
            sentence_results = build_sentence_results(doc)
        except Exception as exc:
            self._send_json(500, {"error": f"NLP processing failed: {exc}"})
            return

        self._send_json(200, sentence_results)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        self._send_json(405, {"error": "Method not allowed. Use POST /message."})


def main():
    print("Initializing Stanza pipeline...")
    print("Note: If this is the first run, Stanza will download models.")

    try:
        NLPHandler.pipelines["en"] = stanza.Pipeline(
            lang="en", processors="tokenize,mwt,pos,lemma,depparse,ner"
        )
    except Exception as exc:
        print(f"Error initializing Stanza: {exc}")
        return

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), NLPHandler)

    print(f"Server running on http://{host}:{port}")
    print("POST JSON to /message with both text and language fields")
    print(
        'Example: curl -X POST http://localhost:8000/message -H "Content-Type: application/json" --data \'{"text":"Who is Ada Lovelace?","language":"en"}\''
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
