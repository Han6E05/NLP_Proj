import pandas as pd
import re


def convert_csv_to_incoming_reply_corrected(in_path):
    """
    Convert CSV data with Persona and chat columns to incoming/reply structure with corrected pairing.

    Args:
        in_path: Path to the input CSV file

    Returns:
        List of dictionaries with 'incoming' and 'reply' keys
    """

    # Read the CSV file
    df = pd.read_csv(in_path)

    all_pairs = []

    # Process each row in the dataframe
    for idx, row in df.iterrows():
        persona = str(row['Persona']).strip()
        chat = str(row['chat']).strip().strip('"')

        # Clean up the chat string
        chat = chat.replace('\\n', '\n').replace('\n', ' ').replace('  ', ' ')

        # Split the chat into potential utterances
        # We'll use a more sophisticated approach to identify speaker changes
        # Look for conversation patterns where speakers alternate

        # First, try to identify individual messages by looking for common conversation starters
        # Split the entire conversation into sentences
        sentences = re.split(r'(?<=[.!?])\s+', chat)

        # Clean up sentences
        sentences = [s.strip() for s in sentences if s.strip()]

        # Now identify speaker boundaries by looking for common first-person expressions
        # that likely start a new speaker's turn
        utterances = []
        current_utterance = ""

        for sentence in sentences:
            # Add sentence to current utterance
            if current_utterance:
                current_utterance += " " + sentence
            else:
                current_utterance = sentence

            # Check if this sentence ends with a clear indication of a speaker change
            # Common indicators of speaker change: "you", "do you", "what", "that", "hi", etc.
            # But we need to be more careful - look for complete thoughts that likely end a turn
            if any(end_marker in sentence.lower() for end_marker in ['?', '!', '.']):
                # Check if the next sentence likely starts a new turn
                utterances.append(current_utterance)
                current_utterance = ""

        # If there's a remaining utterance, add it
        if current_utterance:
            utterances.append(current_utterance)

        # If the above approach doesn't work well, use a more direct approach
        # Split by common conversation starters and look for patterns
        if len(utterances) < 2:
            # Try a different approach: split by likely conversation boundaries
            # Look for common conversation starter patterns that indicate a new speaker
            chat_parts = re.split(
                r'(?<=[.!?])\s+(?=(i am|i think|i like|i do|you |do you|what |that |hi |hello |wow |if |oh |well ))',
                chat)

            # Filter out empty strings and clean up
            utterances = [part.strip().strip('"') for part in chat_parts if part.strip() and len(part.strip()) > 1]

        # If still not good, try to split more carefully
        if len(utterances) < 2:
            # Use a more sophisticated approach to identify actual conversation exchanges
            # Start with the original chat and find the most likely conversation boundaries
            # This is tricky without knowing the original speaker tags

            # A simpler approach: look for common greeting patterns and split from there
            if 'hi' in chat.lower() or 'hello' in chat.lower():
                # Split the conversation by looking for common conversation patterns
                # The first part is usually a greeting, then response, etc.
                conversation = chat

                # Find positions where new speakers typically start
                # This is challenging without explicit speaker labels
                # Let's try to identify the pattern: greeting, response, next topic, response, etc.

                # Split by punctuation followed by likely speaker changes
                potential_splits = re.split(r'(?<=[.!?])\s+', conversation)

                # Group these into likely conversation turns
                # This requires identifying which parts belong to the same speaker
                current_turn = []
                turns = []

                for part in potential_splits:
                    clean_part = part.strip().strip('"')
                    if clean_part:
                        # Check if this part starts with a common speaker indicator
                        if any(clean_part.lower().startswith(start) for start in
                               ['i ', 'i\'', 'you ', 'do ', 'what ', 'that ', 'hi ', 'hello ', 'wow ']):
                            if current_turn:
                                # Save the current turn
                                turns.append(' '.join(current_turn))
                                current_turn = [clean_part]
                            else:
                                current_turn = [clean_part]
                        else:
                            # Add to current turn
                            current_turn.append(clean_part)

                # Add the last turn
                if current_turn:
                    turns.append(' '.join(current_turn))

                utterances = [turn.strip() for turn in turns if turn.strip()]

        # If still not good, use the raw split approach but be more careful
        if len(utterances) < 2:
            # Split by common sentence endings and group by likely speakers
            raw_parts = chat.split('. ')
            utterances = []
            current_utterance = ""

            for part in raw_parts:
                clean_part = part.strip().strip('"')
                if clean_part:
                    # Check if this part seems to be from a different speaker based on content
                    if current_utterance and any(indicator in clean_part.lower() for indicator in
                                                 ['you ', 'do you', 'what ', 'hi ', 'hello ']):
                        # This likely starts a new speaker's turn
                        if current_utterance.strip():
                            utterances.append(current_utterance.strip())
                        current_utterance = clean_part
                    elif current_utterance:
                        current_utterance += ". " + clean_part
                    else:
                        current_utterance = clean_part

            if current_utterance.strip():
                utterances.append(current_utterance.strip())

        # Now pair up utterances alternating between incoming and reply
        # Assuming the conversation starts with an "incoming" message
        for i in range(len(utterances) - 1):
            pair = {
                'incoming': utterances[i],
                'reply': utterances[i + 1]
            }
            all_pairs.append(pair)

    return all_pairs


def save_pairs_to_csv_corrected(pairs, out_path):
    """
    Save the incoming/reply pairs to a CSV file with only incoming and reply columns.

    Args:
        pairs: List of dictionaries with 'incoming' and 'reply' keys
        out_path: Path to save the output CSV file
    """
    df = pd.DataFrame(pairs)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(pairs)} conversation pairs to {out_path}")


# Example usage:
if __name__ == "__main__":
    in_path = "personality.csv"

    # Convert the data
    pairs = convert_csv_to_incoming_reply_corrected(in_path)

    # Print the first few pairs to verify
    print(f"Total conversation pairs: {len(pairs)}")
    print("\nFirst 5 pairs:")
    for i, pair in enumerate(pairs[:5]):
        print(f"\nPair {i + 1}:")
        print(f"  Incoming: \"{pair['incoming']}\"")
        print(f"  Reply: \"{pair['reply']}\"")

    # Save to a new CSV with only incoming and reply columns
    out_path = "personality.csv"
    save_pairs_to_csv_corrected(pairs, out_path)

    print(f"\nConversion complete! Processed {len(pairs)} conversation pairs.")
    print(f"Output saved to {out_path} with only 'incoming' and 'reply' columns.")