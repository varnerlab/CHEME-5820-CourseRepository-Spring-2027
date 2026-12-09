# CHEME 5820 Spring 2027

Machine Learning and Artificial Intelligence Methods for Engineers, Cornell University.

This site documents the course code library, the Julia package
`VLDataScienceMachineLearningPackage`. The library lives in this repository under `code/`, so
you do not install a separate package or add a package registry.

## Using the library

Every course notebook activates the Julia environment at the top level of the repository and loads
the library with one line:

```julia
using VLDataScienceMachineLearningPackage
```

The Library page lists every function and type that the library exports, with its documentation.

## Where things live

| Path | Contents |
|---|---|
| `code/` | The course library: the model types, the `build(...)` functions that create them, and the algorithms that the notebooks call |
| `weeks/` | Lecture notebooks and labs, organized by week |
| `docs/` | The source for this site |

## Deeper dives

Some lectures come with optional notebooks that work through the mathematics behind a method. The
names of these notebooks contain `Advanced` or `Derivation`.
