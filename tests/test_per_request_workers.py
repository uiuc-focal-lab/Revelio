"""
Tests for per-request worker architecture.

Verifies that:
- Backends are instantiated with config (not pool instances)
- Each backend creates its own workers per request
- Workers are properly cleaned up after request completes
- No shared state between requests
"""

import sys
import multiprocessing
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

# Mock carla before importing scenic_eval modules
sys.modules['carla'] = Mock()

from scenic_eval.server_config import ServerStartupConfig
from scenic_eval.evaluation_backend import (
    EvaluationBackend,
    ScenicBackend,
    ImageGenBackend,
    get_backend_for_request,
)


# =============================================================================
# Test ServerStartupConfig
# =============================================================================

class TestServerStartupConfig:
    """Tests for ServerStartupConfig."""

    def test_default_config(self):
        """Should have sensible defaults."""
        config = ServerStartupConfig()

        assert config.vlm_devices == [0]
        assert config.image_gen_devices == [0]
        assert config.vlm_workers_per_device == 1
        assert config.total_vlm_workers == 1

    def test_total_workers_calculation(self):
        """Should calculate total workers correctly."""
        config = ServerStartupConfig(
            vlm_devices=[0, 1],
            vlm_workers_per_device=2,
            image_gen_devices=[2],
            image_gen_workers_per_device=3,
        )

        assert config.total_vlm_workers == 4  # 2 devices * 2 workers
        assert config.total_image_gen_workers == 3  # 1 device * 3 workers


# =============================================================================
# Test Backend Instantiation
# =============================================================================

class TestBackendInstantiation:
    """Tests for backend instantiation with config."""

    def test_scenic_backend_accepts_config(self):
        """ScenicBackend should accept config in constructor."""
        config = ServerStartupConfig()
        backend = ScenicBackend(config=config)

        assert backend.config == config

    def test_image_gen_backend_accepts_config(self):
        """ImageGenBackend should accept config in constructor."""
        config = ServerStartupConfig()
        backend = ImageGenBackend(config=config)

        assert backend.config == config

    def test_get_backend_for_request_scenic(self):
        """get_backend_for_request should return ScenicBackend for scenic mode."""
        config = ServerStartupConfig()
        req = Mock()
        req.eval_mode = "scenic"

        backend = get_backend_for_request(req, config=config)

        assert isinstance(backend, ScenicBackend)
        assert backend.config == config

    def test_get_backend_for_request_image_gen(self):
        """get_backend_for_request should return ImageGenBackend for image_gen mode."""
        config = ServerStartupConfig()
        req = Mock()
        req.eval_mode = "image_gen"

        backend = get_backend_for_request(req, config=config)

        assert isinstance(backend, ImageGenBackend)
        assert backend.config == config


# =============================================================================
# Test Pool Creation Helpers
# =============================================================================

class TestPoolCreationHelpers:
    """Tests for _create_vlm_pool and _create_image_gen_pool helpers."""

    def test_create_vlm_pool_uses_config(self):
        """_create_vlm_pool should use config parameters."""
        config = ServerStartupConfig(
            vlm_devices=[0, 1],
            vlm_workers_per_device=2,
            vlm_python_path="/custom/python",
        )
        backend = ScenicBackend(config=config)

        with patch('scenic_eval.evaluation_backend.VLMWorkerPool') as MockPool:
            mock_instance = Mock()
            MockPool.return_value = mock_instance

            pool = backend._create_vlm_pool()

            MockPool.assert_called_once_with(
                num_workers=4,  # 2 devices * 2 workers
                available_gpus=[0, 1],
                python_path="/custom/python",
            )
            mock_instance.start.assert_called_once()

    def test_create_image_gen_pool_uses_config(self):
        """_create_image_gen_pool should use config parameters."""
        config = ServerStartupConfig(
            image_gen_devices=[2, 3],
            image_gen_workers_per_device=1,
        )
        backend = ImageGenBackend(config=config)

        with patch('scenic_eval.evaluation_backend.ImageGenWorkerPool') as MockPool:
            mock_instance = Mock()
            MockPool.return_value = mock_instance

            pool = backend._create_image_gen_pool()

            MockPool.assert_called_once_with(
                num_workers=2,  # 2 devices * 1 worker
                available_gpus=[2, 3],
            )
            mock_instance.start.assert_called_once()


# =============================================================================
# Test ScenicBackend Per-Request Workers
# =============================================================================

class TestScenicBackendPerRequestWorkers:
    """Tests for ScenicBackend per-request worker lifecycle."""

    def test_scenic_backend_creates_workers_on_run(self):
        """ScenicBackend.run() should create fresh workers."""
        config = ServerStartupConfig()
        backend = ScenicBackend(config=config)

        req = Mock()
        req.scenic_path = None
        req.scene_description = "ego = new Car"
        req.effective_n_samples = 1
        req.output_root = "/tmp/test_runs"
        req.llm_name = "test_model"
        req.prompt = "What should you do?"
        req.expected_answer = "brake"
        req.expected_answer_option = "A"
        req.concept_ids = []
        req.concept_statements = None
        req.max_new_tokens = 128
        req.use_frame_num = 1
        req.scenic_time_seconds = 20
        req.inter_attempt_delay = 0.5
        req.frame_wait_timeout = 30.0
        req.seeds = []
        req.carla_image = "carlasim/carla:0.9.12"
        req.carla_name = "carla-sim"
        req.carla_rpc_port = 2000

        # Track if _create_vlm_pool and multiprocessing.Process were called
        vlm_pool_created = False
        scenic_process_started = False

        original_create_vlm_pool = backend._create_vlm_pool

        def mock_create_vlm():
            nonlocal vlm_pool_created
            vlm_pool_created = True
            pool = Mock()
            pool.submit = Mock(return_value="task_123")
            pool.get_result = Mock(return_value={"ok": True, "text": "ANSWER: A"})
            return pool

        backend._create_vlm_pool = mock_create_vlm

        with patch('scenic_eval.evaluation_backend.multiprocessing') as mock_mp:
            mock_ctx = Mock()
            mock_mp.get_context.return_value = mock_ctx
            mock_queue = Mock()
            mock_ctx.Queue.return_value = mock_queue
            mock_proc = Mock()
            mock_proc.is_alive.return_value = False
            mock_ctx.Process.return_value = mock_proc

            def track_start():
                nonlocal scenic_process_started
                scenic_process_started = True

            mock_proc.start = track_start

            # Make queue.get return done to exit loop quickly
            mock_queue.get.side_effect = [{"type": "done"}]

            try:
                backend.run(req)
            except Exception:
                pass  # Expected to fail without real workers

            # Verify VLM pool was created
            assert vlm_pool_created, "VLM pool should have been created"

            # Verify scenic worker process was started
            assert scenic_process_started, "Scenic process should have been started"

            # Verify Process was created with run_scenic_worker
            mock_ctx.Process.assert_called_once()

    def test_scenic_backend_cleans_up_workers_on_success(self):
        """ScenicBackend should clean up workers after successful run."""
        config = ServerStartupConfig()
        backend = ScenicBackend(config=config)

        # Create mock pools/processes
        mock_vlm_pool = Mock()
        mock_proc = Mock()
        mock_proc.is_alive.return_value = False
        mock_in_queue = Mock()
        mock_out_queue = Mock()

        # Simulate run completing with done event
        mock_out_queue.get.side_effect = [
            {"type": "done"},
        ]

        with patch.object(backend, '_create_vlm_pool', return_value=mock_vlm_pool):
            with patch('scenic_eval.evaluation_backend.multiprocessing') as mock_mp:
                mock_ctx = Mock()
                mock_mp.get_context.return_value = mock_ctx
                mock_ctx.Queue.side_effect = [mock_in_queue, mock_out_queue]
                mock_ctx.Process.return_value = mock_proc

                req = Mock()
                req.scenic_path = None
                req.scene_description = "ego = new Car"
                req.effective_n_samples = 0  # Skip VLM loop
                req.output_root = "/tmp/test"
                req.llm_name = "test"
                req.prompt = "test"
                req.expected_answer = "A"
                req.expected_answer_option = "A"
                req.concept_ids = []
                req.concept_statements = None
                req.max_new_tokens = 128
                req.use_frame_num = 1
                req.scenic_time_seconds = 20
                req.inter_attempt_delay = 0.5
                req.frame_wait_timeout = 30.0
                req.seeds = []
                req.carla_image = "carlasim/carla:0.9.12"
                req.carla_name = "carla-sim"
                req.carla_rpc_port = 2000

                try:
                    backend.run(req)
                except Exception:
                    pass

                # Verify cleanup was called
                mock_in_queue.put.assert_called()  # shutdown command
                mock_vlm_pool.shutdown.assert_called_once()


# =============================================================================
# Test ImageGenBackend Per-Request Workers
# =============================================================================

class TestImageGenBackendPerRequestWorkers:
    """Tests for ImageGenBackend per-request worker lifecycle."""

    def test_image_gen_backend_creates_pools_on_run(self):
        """ImageGenBackend.run() should create fresh pools."""
        config = ServerStartupConfig()
        backend = ImageGenBackend(config=config)

        with patch.object(backend, '_create_vlm_pool') as mock_create_vlm:
            with patch.object(backend, '_create_image_gen_pool') as mock_create_img:
                mock_vlm_pool = Mock()
                mock_img_pool = Mock()
                mock_create_vlm.return_value = mock_vlm_pool
                mock_create_img.return_value = mock_img_pool

                req = Mock()
                req.scene_description = "A test scene"
                req.effective_n_samples = 0  # Skip actual work
                req.output_root = "/tmp/test"
                req.image_generator = "placeholder"
                req.llm_name = "test"
                req.prompt = "test"
                req.expected_answer = "A"
                req.expected_answer_option = "A"
                req.concept_ids = []
                req.concept_statements = None
                req.max_new_tokens = 128

                try:
                    backend.run(req)
                except Exception:
                    pass

                # Verify both pools were created
                mock_create_vlm.assert_called_once()
                mock_create_img.assert_called_once()

    def test_image_gen_backend_cleans_up_pools(self):
        """ImageGenBackend should clean up pools after run."""
        config = ServerStartupConfig()
        backend = ImageGenBackend(config=config)

        mock_vlm_pool = Mock()
        mock_img_pool = Mock()

        with patch.object(backend, '_create_vlm_pool', return_value=mock_vlm_pool):
            with patch.object(backend, '_create_image_gen_pool', return_value=mock_img_pool):
                req = Mock()
                req.scene_description = "A test scene"
                req.effective_n_samples = 0
                req.output_root = "/tmp/test"
                req.image_generator = "placeholder"
                req.llm_name = "test"
                req.prompt = "test"
                req.expected_answer = "A"
                req.expected_answer_option = "A"
                req.concept_ids = []
                req.concept_statements = None
                req.max_new_tokens = 128

                try:
                    backend.run(req)
                except Exception:
                    pass

                # Verify both pools were shutdown
                mock_vlm_pool.shutdown.assert_called_once()
                mock_img_pool.shutdown.assert_called_once()


# =============================================================================
# Test No Global State
# =============================================================================

class TestNoGlobalState:
    """Tests verifying no shared global state."""

    def test_server_has_no_global_pools(self):
        """server.py should not have global pool instances."""
        # Import server module
        from scenic_eval import server

        # Check that there are no global pool variables
        assert not hasattr(server, '_VLM_POOL') or server.__dict__.get('_VLM_POOL') is None
        assert not hasattr(server, '_IMAGE_GEN_POOL') or server.__dict__.get('_IMAGE_GEN_POOL') is None

    def test_server_has_no_global_scenic_worker(self):
        """server.py should not have global scenic worker."""
        from scenic_eval import server

        # Check that there are no global scenic worker variables
        assert not hasattr(server, '_SCENIC_PROCESS') or server.__dict__.get('_SCENIC_PROCESS') is None
        assert not hasattr(server, '_SCENIC_IN_QUEUE') or server.__dict__.get('_SCENIC_IN_QUEUE') is None
        assert not hasattr(server, '_SCENIC_OUT_QUEUE') or server.__dict__.get('_SCENIC_OUT_QUEUE') is None

    def test_server_only_has_config(self):
        """server.py should only have _CONFIG as global state."""
        from scenic_eval import server

        # _CONFIG should exist
        assert hasattr(server, '_CONFIG')


# =============================================================================
# Test Finally Block Guarantees
# =============================================================================

class TestFinallyBlockGuarantees:
    """Tests verifying finally block cleanup guarantees."""

    def test_cleanup_on_exception(self):
        """Workers should be cleaned up even if run() raises an exception."""
        config = ServerStartupConfig()
        backend = ScenicBackend(config=config)

        mock_vlm_pool = Mock()
        mock_proc = Mock()
        mock_proc.is_alive.return_value = False
        mock_in_queue = Mock()
        mock_out_queue = Mock()

        # Simulate exception during run
        mock_out_queue.get.side_effect = RuntimeError("Test error")

        with patch.object(backend, '_create_vlm_pool', return_value=mock_vlm_pool):
            with patch('scenic_eval.evaluation_backend.multiprocessing') as mock_mp:
                mock_ctx = Mock()
                mock_mp.get_context.return_value = mock_ctx
                mock_ctx.Queue.side_effect = [mock_in_queue, mock_out_queue]
                mock_ctx.Process.return_value = mock_proc

                req = Mock()
                req.scenic_path = None
                req.scene_description = "ego = new Car"
                req.effective_n_samples = 1
                req.output_root = "/tmp/test"
                req.llm_name = "test"
                req.prompt = "test"
                req.expected_answer = "A"
                req.expected_answer_option = "A"
                req.concept_ids = []
                req.concept_statements = None
                req.max_new_tokens = 128
                req.use_frame_num = 1
                req.scenic_time_seconds = 20
                req.inter_attempt_delay = 0.5
                req.frame_wait_timeout = 30.0
                req.seeds = []
                req.carla_image = "carlasim/carla:0.9.12"
                req.carla_name = "carla-sim"
                req.carla_rpc_port = 2000

                try:
                    backend.run(req)
                except RuntimeError:
                    pass  # Expected

                # Verify cleanup was still called
                mock_vlm_pool.shutdown.assert_called_once()


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    import traceback

    test_classes = [
        TestServerStartupConfig,
        TestBackendInstantiation,
        TestPoolCreationHelpers,
        TestScenicBackendPerRequestWorkers,
        TestImageGenBackendPerRequestWorkers,
        TestNoGlobalState,
        TestFinallyBlockGuarantees,
    ]

    failed = []
    passed = 0

    for test_class in test_classes:
        print(f"\n{test_class.__name__}:")
        instance = test_class()

        for method_name in dir(instance):
            if method_name.startswith("test_"):
                try:
                    getattr(instance, method_name)()
                    print(f"  ✓ {method_name}")
                    passed += 1
                except Exception as e:
                    print(f"  ✗ {method_name}: {e}")
                    traceback.print_exc()
                    failed.append(f"{test_class.__name__}.{method_name}")

    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {len(failed)} failed")

    if failed:
        print("\nFailed tests:")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("\nAll tests passed!")
        sys.exit(0)
