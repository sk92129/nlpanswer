import stanza
import logging

# Suppress noisy stanza logs unless necessary
logging.getLogger("stanza").setLevel(logging.WARNING)

def analyze_question(pipeline, text):
    """Analyzes the given text using the Stanza pipeline."""
    doc = pipeline(text)
    
    print(f"\n--- Analysis for: '{text}' ---")
    
    # Extract entities
    entities = [(ent.text, ent.type) for ent in doc.ents]
    if entities:
        print("\nNamed Entities:")
        for text, type_ in entities:
            print(f"  - {text} ({type_})")
    
    # Extract token information (Lemma, POS, Dependency)
    print("\nTokens:")
    for sentence in doc.sentences:
        for word in sentence.words:
            print(f"  {word.text:12} | Lemma: {word.lemma:12} | "
                  f"POS: {word.pos:5} | Dependency: {word.deprel:10} | Head: {sentence.words[word.head-1].text if word.head > 0 else 'root'}")
    print("-" * 40 + "\n")


def main():
    print("Initializing Stanza pipeline...")
    print("Note: If this is the first run, Stanza will download the necessary models (~500MB).")
    
    # Initialize the English pipeline
    # We specify processors we care about for answering questions:
    # tokenize, mwt, pos, lemma, depparse (dependency parsing), ner (named entity recognition)
    try:
        nlp = stanza.Pipeline(lang='en', processors='tokenize,mwt,pos,lemma,depparse,ner')
        print("Pipeline initialized successfully!")
    except Exception as e:
        print(f"Error initializing Stanza: {e}")
        return

    print("\n" + "="*50)
    print("Welcome to the Stanza NLP Question Analyzer!")
    print("Type your questions below. Type 'quit' or 'exit' to stop.")
    print("="*50 + "\n")

    while True:
        try:
            user_input = input("Ask a question > ")
            user_input = user_input.strip()
            
            if user_input.lower() in ('quit', 'exit', 'q'):
                print("Goodbye!")
                break
                
            if not user_input:
                continue
                
            analyze_question(nlp, user_input)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
