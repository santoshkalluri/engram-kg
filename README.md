# engram

**Ask your codebase questions and see what breaks before you change it.**

engram reads a project once and builds a map of it: every function, who calls it, and how the parts connect. You can ask it things in the terminal, and so can your AI agent.

![engram impact lists everything that depends on one function, step by step](docs/images/impact.png)

<sub>Real output, on a tiny made-up shop.</sub>

## Why use it

- **See what breaks.** `engram impact` lists everything that depends on a function, directly and further away.
- **Find the right code.** `engram query` answers a question with the real code and its line numbers, not only file names.
- **It says how sure it is.** Each link is marked: read from the code, guessed, or seen while running.
- **Private and simple.** It runs on your computer with plain Python and SQLite. Building the map uses no AI and no key.

## Install

You need **Python 3.11+**.

```sh
git clone https://github.com/santoshkalluri/engram-kg.git
cd engram-kg
python3 -m venv .venv
.venv/bin/pip install -e '.[treesitter]'
export PATH="$PWD/.venv/bin:$PATH"
```

Then go to any project:

```sh
cd ~/your-project
engram build .
engram query "how does login check the password?"
engram impact check_password
```

## The commands you will use

| Command | What you get |
| --- | --- |
| `engram build .` | make or update the map (only changed files are read again) |
| `engram query "..."` | the code that answers your question |
| `engram impact NAME` | what breaks if you change it |
| `engram explain NAME` | one function: where it is, who calls it, what it calls |
| `engram path A B` | how A reaches B |
| `engram why NAME` | its git history: why it is the way it is |
| `engram viz` | the whole map as a picture in your browser |

![engram path and engram explain](docs/images/path.png)

## See the whole project

`engram viz` draws the map. This is engram's own code:

![A coloured map of about 1,200 parts and how they connect](docs/images/graph.png)

## Use it with an AI agent

engram speaks MCP, so agents such as Claude Code and Codex can ask it directly. For Claude Code:

```sh
claude mcp add engram -- engram serve
```

## How it works

![engram reads the project, connects the parts, stores them in one database, and answers questions](docs/images/architecture.png)

It reads Python, C, C++ and Solidity most deeply, and many other languages through [tree-sitter](https://tree-sitter.github.io/tree-sitter/). It also reads documents and git history. The [reference](docs/REFERENCE.md) covers every feature.

## Good to know

- **The map can miss things.** Code that is called in unusual ways may not show up. `engram blindspots` tells you what it cannot see.
- **`engram audit` is not finished.** It works, but don't treat its numbers as proof that code was understood.
- **Benchmarks are my own.** Method, numbers and known misses are in [BENCHMARK.md](BENCHMARK.md) and [`bench/`](bench).

## License

[MIT](LICENSE)
