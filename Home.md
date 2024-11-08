
# textsum wiki

Welcome to the textsum wiki!

textsum is a utility package that allows you to apply transformer-based summarization models to text documents of arbitrary length. The package includes a command line interface (CLI) and a user interface demo using `gradio`.

It was originally built as an extension/generalization of the [document summarization](<https://huggingface.co/spaces/pszemraj/document-summarization>) space on huggingface. 

## Contents

The purpose of this wiki is to document how to _practically_ use transformer models for summarization, what the parameters do, and how to improve performance. 

1. [inference parameters](https://github.com/pszemraj/textsum/wiki/Inference-&-Parameters) - what do they do, what values to use.
2. [Examples and demos](https://github.com/pszemraj/textsum/wiki/Examples-and-Demos) - A (small) list of demos and examples.
3. [consolidating summaries](https://github.com/pszemraj/textsum/wiki/consolidating-summaries) - how to use a secondary text2text model for map-reduce summarization
4. [synthsumm](https://github.com/pszemraj/textsum/wiki/synthsumm) - summarization models trained on synthetic data show improved generalization 


## Installation

The package can be installed using `pip` from pypi:

```bash
pip install textsum
```

Please have a look at the README for more details/options.
