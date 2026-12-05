# Berkeley Function Calling Leaderboard

These files come from the official BFCL-v4 AST evaluator at revision `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`. The upstream Apache 2.0 license is included in this directory. [Gorilla source](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval)

Imports are local. The checkpoint emits original tool names, so the name converter uses the upstream `underscore_to_dot=False` behavior directly. Converter self-tests were omitted. The AST grading rules and Java and JavaScript conversions come from upstream.
