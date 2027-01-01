#!./venv/bin/python3
import argparse
import asyncio
from datetime import datetime
import os
import sys
from transformers import AutoTokenizer

# Ensure the project root is on sys.path when invoked directly as ./src/main.py
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.config import set_config_path, load_config
from src.utils.metrics import set_shared_tokenizer
from src.utils.monitoring import ProcessReporter
from src.core.agent import AgentCore
from src.components.notes import StructuredNotesComponent
from src.components.knowledge import KnowledgeBaseComponent
from src.components.logger import AuditLogComponent
from src.components.tiered import TieredMemoryComponent
from src.components.critic import CriticComponent
from src.components.system import SystemComponent
from src.components.tasks import TaskQueueComponent
from src.components.clock import ClockComponent
from src.components.directives import DirectivesComponent
from src.components.vector_memory import VectorMemoryComponent
from src.components.global_search import GlobalSearchComponent
from src.components.subconscious import SubconsciousRecallComponent
from src.components.spreading_activation import SpreadingActivationComponent
from src.components.memory_gardener import MemoryGardenerComponent
from src.components.executive_assistant import ExecutiveAssistantComponent
from src.components.belief_graph import BeliefGraphComponent, BeliefArchivist
from src.components.dreamer import DreamerComponent
from src.components.file_reader import FileReaderComponent
from src.components.video_watcher import VideoWatcherComponent, LobsterWatchManager
from src.components.oracle import OracleComponent
from src.components.self_oracle import SelfOracleComponent, SelfOracleRunner
from src.components.image_gen import ImageGenComponent
from src.components.speaker import SpeakerComponent
from src.components.robot import RobotComponent
from src.components.roboctl import RoboctlComponent
from src.components.nvr import NVRComponent
from src.components.skills import SkillComponent
from src.components.workspace import WorkspaceComponent
from src.components.thread_presence import ThreadRegistry, ThreadPresenceComponent
from src.adapters.mqtt import MQTTAdapter
from src.adapters.discord_adapter import DiscordAdapter


def _load_shared_tokenizer(config: dict):
    tokenizer_model = config.get("tokenizer", {}).get("model_name", "unsloth/gemma-7b")
    try:
        tok = AutoTokenizer.from_pretrained(tokenizer_model, model_max_length=100000)
    except Exception as e:
        print(f"[Memory Warning] Could not load tokenizer '{tokenizer_model}': {e}")
        print("[Memory Warning] Falling back to 'gpt2' tokenizer for approximate token counting.")
        tok = AutoTokenizer.from_pretrained("gpt2", model_max_length=100000)
    set_shared_tokenizer(tok)
    return tok


def _create_shared_log_file(config: dict) -> str:
    log_dir = config.get("logging", {}).get("log_dir", "logs")
    os.makedirs(log_dir, exist_ok=True)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(log_dir, f"session_{session_id}.jsonl")


def _register_thread_components(
    agent: AgentCore,
    config: dict,
    thread_id: str = "main",
    shared_tokenizer=None,
    shared_log_file: str = None,
    registry: ThreadRegistry = None,
    role: str = "General consciousness thread",
    enabled_components: list = None,
    shared_self_oracle_runner: SelfOracleRunner = None,
):
    sub_mode = config.get("subconscious", {}).get("mode", "standard")
    sa_enabled = config.get("spreading_activation", {}).get("enabled", False)
    if sub_mode == "spreading_activation" or sa_enabled:
        agent.register_component(SpreadingActivationComponent(thread_id=thread_id))
    else:
        agent.register_component(SubconsciousRecallComponent(thread_id=thread_id))

    agent.register_component(ClockComponent())
    agent.register_component(DirectivesComponent())
    if registry is not None:
        agent.register_component(
            ThreadPresenceComponent(registry=registry, thread_id=thread_id, role=role)
        )
    agent.register_component(SystemComponent())
    agent.register_component(AuditLogComponent(thread_id=thread_id, log_file=shared_log_file))
    agent.register_component(
        TieredMemoryComponent(thread_id=thread_id, tokenizer=shared_tokenizer)
    )

    if enabled_components is not None:
        requested = {str(c).strip().lower() for c in enabled_components}
    else:
        requested = None

    def _wants(*aliases: str) -> bool:
        if requested is None:
            return True
        return any(a.lower() in requested for a in aliases)

    critic_enabled_cfg = config.get("critic", {}).get("enabled", True)
    if (requested is not None and _wants("critic", "criticcomponent")) or (
        requested is None and critic_enabled_cfg
    ):
        agent.register_component(CriticComponent())

    if _wants("memory_gardener", "memorygardenercomponent") and (
        sub_mode == "spreading_activation" or sa_enabled
    ):
        if requested is not None or thread_id in ("main", "mind"):
            agent.register_component(MemoryGardenerComponent(thread_id=thread_id))

    if _wants("tasks", "task_queue", "taskqueuecomponent"):
        agent.register_component(TaskQueueComponent())
    if _wants("notes", "structured_notes", "structurednotescomponent"):
        agent.register_component(StructuredNotesComponent())

    bg_enabled_cfg = config.get("belief_graph", {}).get("enabled", False)
    if bg_enabled_cfg or (
        requested is not None and _wants("belief_graph", "beliefgraphcomponent")
    ):
        agent.register_component(BeliefGraphComponent(thread_id=thread_id))

    ea_enabled_cfg = config.get("executive_assistant", {}).get("enabled", False)
    if (requested is not None and _wants("executive_assistant", "executiveassistantcomponent")) or (
        ea_enabled_cfg
        and _wants(
            "notes",
            "structured_notes",
            "structurednotescomponent",
            "executive_assistant",
            "executiveassistantcomponent",
            "belief_graph",
            "beliefgraphcomponent",
        )
    ):
        agent.register_component(ExecutiveAssistantComponent(thread_id=thread_id, enabled=True))

    dreamer_enabled_cfg = bool(config.get("dreamer", {}).get("enabled", False))
    if dreamer_enabled_cfg or (
        requested is not None and _wants("dreamer", "dreamercomponent")
    ):
        agent.register_component(
            DreamerComponent(
                thread_id=thread_id,
                enabled=True,
                registry=registry,
                log_file=shared_log_file,
            )
        )

    if _wants("knowledge", "knowledge_base", "knowledgebasecomponent"):
        agent.register_component(KnowledgeBaseComponent(thread_id=thread_id))
    if _wants("vector_memory", "vectormemorycomponent"):
        agent.register_component(VectorMemoryComponent(thread_id=thread_id))
    if _wants("global_search", "globalsearchcomponent"):
        agent.register_component(GlobalSearchComponent())
    if _wants(
        "file_reader",
        "filereadercomponent",
        "reader",
        "sequential_reader",
        "sequentialreadercomponent",
        "pdf_viewer",
        "pdf",
        "pdfviewercomponent",
    ):
        agent.register_component(FileReaderComponent(thread_id=thread_id))

    vw_enabled_cfg = config.get("video_watcher", {}).get("enabled", False)
    if vw_enabled_cfg or (
        requested is not None
        and _wants("video_watcher", "videowatchercomponent", "video", "lobster_watch")
    ):
        agent.register_component(VideoWatcherComponent(thread_id=thread_id))

    if _wants("oracle", "oraclecomponent"):
        agent.register_component(OracleComponent())

    so_enabled_cfg = bool(config.get("self_oracle", {}).get("enabled", False))
    if so_enabled_cfg or (
        requested is not None
        and _wants("self_oracle", "selforaclecomponent", "librarian")
    ):
        agent.register_component(
            SelfOracleComponent(
                thread_id=thread_id,
                enabled=True,
                runner=shared_self_oracle_runner,
                log_file=shared_log_file,
            )
        )

    ig_enabled_cfg = config.get("image_gen", {}).get("enabled", False)
    if ig_enabled_cfg or (
        requested is not None
        and _wants("image_gen", "imagegencomponent", "image", "gemini_image")
    ):
        agent.register_component(ImageGenComponent(enabled=True))

    if _wants("speaker", "speakercomponent"):
        agent.register_component(SpeakerComponent())

    nvr_cfg = config.get("nvr", {})
    nvr_enabled = bool(nvr_cfg.get("enabled", False))
    if nvr_enabled and (requested is None or _wants("nvr", "nvrcomponent", "unifi_nvr")):
        agent.register_component(NVRComponent(thread_id=thread_id, enabled=True))

    robot_cfg = config.get("robot", {})
    robot_enabled = bool(
        robot_cfg.get("enabled", bool(robot_cfg.get("base_url") or robot_cfg.get("api_url")))
    )
    roboctl_cfg = config.get("roboctl", {})
    roboctl_enabled = bool(
        roboctl_cfg.get("enabled", bool(roboctl_cfg.get("base_url") or roboctl_cfg.get("api_url")))
    )

    if requested is None:
        # In single-thread/default mode, prefer roboctl over legacy robot if enabled
        if roboctl_enabled and thread_id in ("main", "social"):
            agent.register_component(RoboctlComponent(enabled=True))
        elif robot_enabled and thread_id in ("main", "social"):
            agent.register_component(RobotComponent(enabled=True))
    else:
        if (
            _wants("roboctl", "roboctlcomponent", "jetrover")
            and roboctl_enabled
            and thread_id in ("main", "social")
        ):
            agent.register_component(RoboctlComponent(enabled=True))
        elif (
            _wants("robot", "robotcomponent", "scout", "moorebot")
            and robot_enabled
            and thread_id in ("main", "social")
        ):
            agent.register_component(RobotComponent(enabled=True))

    if _wants("skills", "skillcomponent"):
        agent.register_component(SkillComponent())

    ws_globally_enabled = config.get("workspace", {}).get("enabled", False)
    if requested is None:
        if ws_globally_enabled:
            agent.register_component(WorkspaceComponent())
    elif _wants("workspace", "workspacecomponent") and ws_globally_enabled:
        agent.register_component(WorkspaceComponent())


async def main():
    print("Initializing Thunk Agent...")
    config = load_config()
    shared_tokenizer = _load_shared_tokenizer(config)
    shared_log_file = _create_shared_log_file(config)
    threads_cfg = config.get("threads")

    bg_enabled = bool(config.get("belief_graph", {}).get("enabled", False))
    so_enabled = bool(config.get("self_oracle", {}).get("enabled", False))
    if not so_enabled and isinstance(threads_cfg, dict):
        for t_cfg in threads_cfg.values():
            if isinstance(t_cfg, dict):
                t_comps = {str(x).strip().lower() for x in (t_cfg.get("components") or [])}
                if t_comps & {"self_oracle", "selforaclecomponent", "librarian"}:
                    so_enabled = True
                    break
    shared_so_runner = (
        SelfOracleRunner(config, log_file=shared_log_file) if so_enabled else None
    )

    if not isinstance(threads_cfg, dict) or not threads_cfg:
        agent = AgentCore(thread_id="main")
        _register_thread_components(
            agent,
            config,
            thread_id="main",
            shared_tokenizer=shared_tokenizer,
            shared_log_file=shared_log_file,
            shared_self_oracle_runner=shared_so_runner,
        )
        mqtt_adapter = MQTTAdapter(agent)
        discord_adapter = DiscordAdapter(agent)
        archivist_task = None
        if bg_enabled or any(isinstance(c, BeliefGraphComponent) for c in agent.components):
            archivist = BeliefArchivist(log_file=shared_log_file)
            archivist_task = asyncio.create_task(archivist.run())

        monitor = ProcessReporter()
        monitor_task = asyncio.create_task(monitor.run()) if monitor.enabled else None

        try:
            await asyncio.gather(
                agent.start(),
                mqtt_adapter.start(),
                discord_adapter.start(),
            )
        except asyncio.CancelledError:
            print("\nShutting down gracefully...")
        finally:
            await LobsterWatchManager.shutdown_all()
            if shared_so_runner is not None:
                await shared_so_runner.shutdown()
            if monitor_task is not None:
                monitor_task.cancel()
                await asyncio.gather(monitor_task, return_exceptions=True)
            if archivist_task is not None:
                archivist_task.cancel()
                await asyncio.gather(archivist_task, return_exceptions=True)
        return

    # Multi-thread initialization
    registry = ThreadRegistry()
    for thread_id, t_cfg in threads_cfg.items():
        if not isinstance(t_cfg, dict):
            continue
        role = t_cfg.get("role", "General consciousness thread")
        registry.register_thread(thread_id, role)

    coroutines = []
    agents = []
    for thread_id, t_cfg in threads_cfg.items():
        if not isinstance(t_cfg, dict):
            continue
        role = t_cfg.get("role", "General consciousness thread")
        enabled_components = t_cfg.get("components", None)
        adapters = [str(a).strip().lower() for a in t_cfg.get("adapters", [])]

        agent = AgentCore(
            thread_id=thread_id,
            provider=t_cfg.get("provider"),
            model_name=t_cfg.get("model_name"),
        )
        agents.append(agent)
        registry.register_thread(thread_id, role, core=agent)
        _register_thread_components(
            agent,
            config,
            thread_id=thread_id,
            shared_tokenizer=shared_tokenizer,
            shared_log_file=shared_log_file,
            registry=registry,
            role=role,
            enabled_components=enabled_components,
            shared_self_oracle_runner=shared_so_runner,
        )
        coroutines.append(agent.start())

        if "mqtt" in adapters:
            mqtt_adapter = MQTTAdapter(agent)
            coroutines.append(mqtt_adapter.start())
        if "discord" in adapters:
            discord_adapter = DiscordAdapter(agent)
            coroutines.append(discord_adapter.start())

    archivist_task = None
    if bg_enabled or any(isinstance(c, BeliefGraphComponent) for a in agents for c in a.components):
        archivist = BeliefArchivist(log_file=shared_log_file)
        archivist_task = asyncio.create_task(archivist.run())

    monitor = ProcessReporter()
    monitor_task = asyncio.create_task(monitor.run()) if monitor.enabled else None

    try:
        await asyncio.gather(*coroutines)
    except asyncio.CancelledError:
        print("\nShutting down gracefully...")
    finally:
        await LobsterWatchManager.shutdown_all()
        if shared_so_runner is not None:
            await shared_so_runner.shutdown()
        if monitor_task is not None:
            monitor_task.cancel()
            await asyncio.gather(monitor_task, return_exceptions=True)
        if archivist_task is not None:
            archivist_task.cancel()
            await asyncio.gather(archivist_task, return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thunk Autonomous Agent")
    parser.add_argument("-c", "--config", type=str, help="Path to the TOML configuration file")
    args = parser.parse_args()
    if args.config:
        set_config_path(args.config)

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(0)
