# Data Directory

This repository does not include the FinTabNet.c dataset, page images, PDF annotations, or dataset archives.

Place the local dataset under:

```text
data/FinTabNet.c/
```

Expected local structure:

```text
data/FinTabNet.c/
  annotations/
  images/
```

The experiment scripts assume paths such as:

```text
data/FinTabNet.c/images/<image_id>.jpg
data/FinTabNet.c/annotations/<annotation_file>.json
```

Large dataset files, compressed archives, nested `.git` folders, and Git LFS objects should not be committed to this repository. Please obtain the dataset from its official source and follow its license terms.

