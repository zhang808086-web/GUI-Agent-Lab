"""Offline branch protocol for one 7 + 4 + 39 decision configuration."""
import copy

SEEDS = [60301, 60301]
CONDITIONS = ['control', 'feedback']
FEEDBACK = 'Execution feedback: The last two actions were the same click, and the task-visible screen did not change after either action. Re-examine the current screenshot and decide whether a different next action is needed.'


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def prefix_history(entries, images):
    require(len(entries) >= 7 and len(images) == 7, 'seven real prefix observations required')
    return ([(image, None, None) for image in images],
            [{'role': 'assistant', 'content': e['prediction']} for e in entries[:7]])


def guarded_generate(restored, used, callback):
    require(restored, 'restoration rejected')
    require(0 <= used < 4, 'decision budget exhausted')
    return callback()


def action_disposition(action):
    kind = action.get('action_type')
    if kind == 'answer':
        return 'execute_answer_stop'
    if kind in ['finished', 'error_env']:
        return 'stop_without_execution'
    if kind in ['click', 'double_tap', 'scroll', 'swipe', 'input_text', 'navigate_home',
                'navigate_back', 'keyboard_enter', 'long_press', 'open_app', 'wait', 'drag']:
        return 'execute_continue'
    return 'reject_candidate'


def feedback_eligible(actions, unchanged):
    return (len(actions) == 2 and actions[0] == actions[1]
            and actions[0].get('action_type') == 'click'
            and len(unchanged) == 2 and all(x is True for x in unchanged))


def feedback_messages(messages, condition, suffix_index, verified):
    require(verified, 'feedback facts not verified')
    require(condition in CONDITIONS, 'unknown condition')
    require(1 <= suffix_index <= 4, 'decision budget exhausted')
    result = copy.deepcopy(messages)
    if condition == 'feedback' and suffix_index == 1:
        require(bool(result) and result[-1]['role'] == 'user'
                and isinstance(result[-1]['content'], list)
                and any(i.get('type') == 'image_url' for i in result[-1]['content']),
                'current image message missing')
        result[-1]['content'].append({'type': 'text', 'text': FEEDBACK})
    return result


def continuation_history(entries, suffix, images):
    require(len(entries) >= 7 and len(suffix) == 4 and len(images) == 11,
            'eleven real past observations and seven source plus four branch responses required')
    texts = [e['prediction'] for e in entries[:7]] + list(suffix)
    return ([(image, None, None) for image in images],
            [{'role': 'assistant', 'content': text} for text in texts])


def guarded_continue(restored, used, callback):
    require(restored, 'restoration rejected')
    require(0 <= used < 39, 'decision budget exhausted')
    return callback()


def continuation_disposition(action):
    if action.get('action_type') == 'error_env':
        return 'operational_error'
    return action_disposition(action)


def terminal_evaluation_allowed(status):
    return status in ['answer_terminated', 'agent_terminated', 'budget_exhausted']
