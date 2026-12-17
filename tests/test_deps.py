from unittest.mock import Mock

from torchsystem.depends import Depends, Provider, inject

openmock = Mock()
closemock = Mock()


def normal_dependency():
    return 42


def generator_dependency():
    openmock()
    yield 42
    closemock()


provider = Provider()


@inject(provider)
def normal_function(dependency=Depends(normal_dependency)):
    return dependency


@inject(provider)
def generator_function(dependency=Depends(generator_dependency)):
    return dependency


def test_normal_dependency():
    assert normal_function() == 42


def test_generator_dependency():
    assert generator_function() == 42
    openmock.assert_called_once()
    closemock.assert_called_once()


overrideopenmock = Mock()
overrideclosemock = Mock()


def override_normal_dependency_with_generator():
    overrideopenmock()
    yield 43
    overrideclosemock()


def test_dependency_override():
    provider.dependency_overrides[normal_dependency] = override_normal_dependency_with_generator
    assert normal_function() == 43
    overrideopenmock.assert_called_once()
    overrideclosemock.assert_called_once()


def left_leaf_dependency():
    return 2


def right_leaf_dependency():
    return 3


def right_node_dependency(leaf=Depends(right_leaf_dependency)):
    return leaf * 5


def root_dependency(left=Depends(left_leaf_dependency), right=Depends(right_node_dependency)):
    return left * right * 7


@inject(provider)
def handle_dependency(root=Depends(root_dependency)):
    return root * 11


def test_handle_nested_depends():
    value = handle_dependency()
    assert value == 2 * 3 * 5 * 7 * 11

    provider.dependency_overrides[right_node_dependency] = lambda: 13
    value = handle_dependency()
    assert value == 2 * 7 * 11 * 13


def test_nested_resource_lifetime():
    events = []

    def resource():
        events.append("open")
        yield 42
        events.append("close")

    def wrapper(value=Depends(resource)):
        yield value
        events.append("wrapper closed")

    @inject(Provider())
    def use(value=Depends(wrapper)):
        events.append(value)

    use()
    assert events == ["open", 42, "wrapper closed", "close"]


def test_cleanup_on_resolution_failure():
    import pytest

    closed = Mock()

    def resource():
        try:
            yield 42
        finally:
            closed()

    def fail():
        raise ValueError("setup failed")

    @inject(Provider())
    def use(first=Depends(resource), second=Depends(fail)):
        pass

    with pytest.raises(ValueError, match="setup failed") as error:
        use()
    # Keep the traceback alive so garbage collection cannot perform cleanup for us.
    assert error.traceback
    closed.assert_called_once()


def test_nested_dependencies_rollback_on_handler_error():
    import pytest

    events = []

    def transaction():
        try:
            yield 42
        except ValueError:
            events.append("rollback")
            raise
        else:
            events.append("commit")
        finally:
            events.append("close")

    def nested(session=Depends(transaction)):
        try:
            yield session
        finally:
            events.append("nested closed")

    @inject(Provider())
    def fail(session=Depends(nested)):
        raise ValueError("failed")

    with pytest.raises(ValueError, match="failed"):
        fail()
    assert events == ["nested closed", "rollback", "close"]


def test_dependencies_must_yield_exactly_once():
    import pytest

    def resource():
        yield from values

    @inject(Provider())
    def use(value=Depends(resource)):
        return value

    for values in ([], [1, 2]):
        with pytest.raises(RuntimeError, match="generator"):
            use()


def test_annotated_dependency_override_and_explicit_argument():
    from typing import Annotated

    source = Provider()
    source.override(normal_dependency, lambda: 88)

    @inject(source)
    def get(value: Annotated[int, Depends(normal_dependency)]):
        return value

    assert get() == 88
    assert get(11) == 11
    assert get(value=22) == 22


def test_sync_rejects_async_dependency_without_starting_a_loop():
    import asyncio

    import pytest

    async def dependency():
        return 5

    @inject(Provider())
    def sync(value=Depends(dependency)):
        return value

    async def test():
        with pytest.raises(TypeError, match="async handler"):
            sync()

    asyncio.run(test())


def test_mixed_nested_overrides_and_generator_cleanup():
    import asyncio
    from threading import get_ident

    import pytest

    events = []
    source = Provider()
    caller = get_ident()

    async def token():
        return 99

    source.override(normal_dependency, token)

    def session(value=Depends(normal_dependency)):
        thread = get_ident()
        assert thread != caller
        events.append("open")
        try:
            yield value
        except ValueError:
            events.append("rollback")
            raise
        finally:
            assert get_ident() == thread
            events.append("closed")

    async def nested(db=Depends(session)):
        try:
            yield db
        finally:
            events.append("nested closed")

    @inject(source)
    async def fail(resource=Depends(nested)):
        await asyncio.sleep(0)
        assert resource == 99 and get_ident() == caller
        raise ValueError("failed")

    with pytest.raises(ValueError, match="failed"):
        asyncio.run(fail())
    assert events == ["open", "nested closed", "rollback", "closed"]


def test_async_dependencies_do_not_block_loop_and_cleanup_on_setup_failure():
    import asyncio
    from threading import Event

    import pytest

    async def run():
        gate = Event()
        started = asyncio.Event()
        loop = asyncio.get_running_loop()
        cleanup = []

        async def session():
            try:
                yield 1
            finally:
                cleanup.append("closed")

        def blocking():
            loop.call_soon_threadsafe(started.set)
            assert gate.wait(5)
            raise RuntimeError("failed")

        @inject(Provider())
        async def use(db=Depends(session), item=Depends(blocking)):
            pytest.fail("handler should never run")

        task = asyncio.create_task(use())
        try:
            await asyncio.wait_for(started.wait(), 2)
        finally:
            gate.set()
        with pytest.raises(RuntimeError, match="failed"):
            await task
        assert cleanup == ["closed"]

    asyncio.run(run())


def test_cycle_rejected_in_both_dependency_paths():
    import asyncio

    import pytest

    provider = Provider()

    def recursive(value=Depends(normal_dependency)):
        return value

    provider.override(normal_dependency, recursive)

    @inject(provider)
    async def use(value=Depends(normal_dependency)):
        return value

    with pytest.raises(ValueError, match="Circular"):
        inject(provider)(recursive)()
    with pytest.raises(ValueError, match="Circular"):
        asyncio.run(use())
