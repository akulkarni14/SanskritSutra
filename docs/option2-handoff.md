# Option 2 engineering handoff

The current application implements Sanskrit–English embedding training, retrieval evaluation and a source-linked demo.
The default run is storage/option2-encoder-v2: last-transformer-block fine-tuning.
The earlier shared-projection pilot remains a separate experiment, not the active default.

See [README](../README.md) for measured results and startup commands,
[architecture](architecture.md) for modules, and [submission](assignment-submission.md) for deliverables.
Optional study, multilingual diagnostics and conceptual-query results are separate reports.

Only embedding parameters are trained. Local Mistral provides optional inference without fine-tuning.
Colab GPU execution and expert relevance review remain external validation steps.
The application is a local research assignment, not a production-ready or expert-validated retrieval system.
