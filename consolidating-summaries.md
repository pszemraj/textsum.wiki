# Consolidating Summary Batches
> aka the 'reduce' step in map-reduce summarization

If you have a document longer than your `token_batch_length`, the document will be split into batches of N tokens, and then summarized one by one. The model doesn't "know" about the summaries of the other batches when it is summarizing a given batch (_they are completed independently to limit memory usage_), so reading these multiple 'independent' summaries can be a bit repetitive. 

This is where a secondary model can be used to consolidate (& improve) the results into one holistic summary.

## Overview of Map-Reduce Summarization

![image](https://github.com/user-attachments/assets/19bf797a-74aa-4b10-9c1f-40d700bb40b3)

The map-reduce summarization approach consists of two main steps:
1. **Map**: Split a long document into chunks and summarize each chunk independently.
2. **Reduce**: Consolidate these individual summaries into a coherent final summary

This approach is useful for handling documents that exceed the context window of the summarization model, while maintaining reasonable memory usage and processing speed.

## Using a Map-Reduce Model

The `pszemraj/bart-large-summary-map-reduce` model is trained to create one coherent summary from several consecutive summarized document chunks. Here's how to use it:

```python
import torch
from transformers import pipeline

pipe = pipeline(
    "text2text-generation",
    model="pszemraj/bart-large-summary-map-reduce",
    device_map="auto",
)

# Input text should be the concatenated summaries from your batches
summaries = "Summary 1... Summary 2... Summary 3..."

# Generate consolidated summary
if torch.cuda.is_available():
    torch.cuda.empty_cache()
res = pipe(
    summaries,
    max_new_tokens=512,  # increase up to 1024 if needed
    num_beams=4,
    early_stopping=True,
    truncation=True,
)
final_summary = res[0]["generated_text"]
```


## Best Practices

1. **Chunk Size**: Choose an appropriate `token_batch_length` that balances between:
   - Maintaining context within each chunk
   - Memory efficiency
   - Processing speed

2. **Summary Length**: When generating individual summaries, consider the total length of all summaries combined, as they will need to fit within the map-reduce model's context window

3. **Quality Control**: 
   - Ensure each batch summary captures key information from its chunk
   - Review the consolidated summary for accuracy and coherence
   - Adjust generation parameters (like `num_beams` and `max_new_tokens`) based on your specific needs

## Integration with textsum

The map-reduce consolidation can be integrated into your `textsum` workflow in several ways:

1. **Manual Integration**:
```python
from textsum.summarize import Summarizer
from transformers import pipeline

# Initialize summarizers
chunk_summarizer = Summarizer()
reduce_pipe = pipeline(
    "text2text-generation",
    model="pszemraj/bart-large-summary-map-reduce",
    device_map="auto"
)

# Process chunks
chunk_summaries = []
for chunk in text_chunks:
    summary = chunk_summarizer.summarize_string(chunk)
    chunk_summaries.append(summary)

# Consolidate summaries
combined_summaries = " ".join(chunk_summaries)
final_summary = reduce_pipe(
    combined_summaries,
    max_new_tokens=512,
    num_beams=4,
    early_stopping=True
)[0]["generated_text"]
```

## Further Reading

- [Google Cloud Blog on Long Document Summarization](https://cloud.google.com/blog/products/ai-machine-learning/long-document-summarization-with-workflows-and-gemini-models)
- [Hugging Face Model Card](https://huggingface.co/pszemraj/bart-large-summary-map-reduce)
- [textsum GitHub Repository](https://github.com/pszemraj/textsum)