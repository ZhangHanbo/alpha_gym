"""Read-only adapters that canonicalize upstream demo formats into our `Episode`.

One module per upstream format; each exposes:

    read_episode(path: Path, episode_index: int) -> Episode
    list_episodes(path: Path) -> list[dict]   # episode metadata previews
"""
