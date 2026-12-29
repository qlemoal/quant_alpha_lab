'''The code editor: open, new, save. Used by the pages Design (strategies/) and Features (custom_features/).'''
import re
from pathlib import Path

import streamlit as st
import ui
from streamlit_ace import st_ace


def files(folder: Path) -> list:
    return sorted((f.stem for f in Path(folder).glob('*.py')), key=lambda s: -(Path(folder) / f'{s}.py').stat().st_mtime)


def open_file(folder: Path, name: str) -> None:
    '''Load the file of the disk in the editor (a new editor key: the component forgets the old text).'''
    text = (Path(folder) / f'{name}.py').read_text()
    s = st.session_state.setdefault('open_files', {})
    k = f'{Path(folder).name}/{name}'
    s[k] = {'disk': text, 'code': text, 'n': s.get(k, {}).get('n', 0) + 1}


def bar(folder: Path, templates: dict, noun: str) -> "str | None":
    '''File chooser and the New button. Returns the open file name.'''
    a, b, c = st.columns([4, 1, 1], vertical_alignment='bottom')
    names, key = files(folder), f'pick_{noun}'
    if st.session_state.get(f'go_{noun}') in names:
        st.session_state[key] = st.session_state.pop(f'go_{noun}')
        st.session_state[f'pop_{noun}'] = False                # close the New box: it covers the buttons
    pick = a.selectbox(f'{noun.capitalize()} file', names, key=key, help=f'The files of {Path(folder).name}/. They are normal Python files: VS Code can open them too.')
    with b.popover('New', width='stretch', key=f'pop_{noun}', on_change='rerun'):
        name = st.text_input('Name', key=f'new_{noun}', placeholder='my_idea', help='Small letters, digits and _')
        kind = st.selectbox('Start from', list(templates), key=f'tpl_{noun}')
        if st.button('Create', type='primary', key=f'create_{noun}'):
            f = Path(folder) / f'{name}.py'
            if not re.fullmatch(r'[a-z][a-z0-9_]{1,48}', name):
                st.error('Use small letters, digits and _ only, and start with a letter.')
            elif f.exists():
                st.error('This name exists already.')
            else:
                f.write_text(templates[kind])
                st.session_state[f'go_{noun}'] = name
                st.rerun()
    if pick and c.button('Reload', width='stretch', key=f'reload_{noun}', help='Take the version of the disk (you changed it in VS Code)'):
        open_file(folder, pick)
    return pick


def edit(folder: Path, name: str, error_line: "int | None" = None, error_text: str = '', height: int = 520) -> dict:
    '''The editor. Returns {'code', 'saved', 'conflict'}.'''
    k = f'{Path(folder).name}/{name}'
    if k not in st.session_state.get('open_files', {}):
        open_file(folder, name)
    s = st.session_state['open_files'][k]
    note = [{'row': error_line - 1, 'column': 0, 'type': 'error', 'text': error_text}] if error_line else None
    if 'start' not in s or s.get('start_n') != s['n']:
        s['start'], s['start_n'] = s['code'], s['n']
    # the text given to the component stays the same while you type: if it changed, the cursor would jump
    code = st_ace(value=s['start'], language='python', theme='dracula' if ui.P['mode'] == 'dark' else 'solarized_light', height=height, font_size=13,
                  tab_size=4, wrap=True, auto_update=True, annotations=note, key=f'ace_{k}_{s["n"]}_{ui.P["mode"]}')
    s['code'] = code if code else s['code']
    now = (Path(folder) / f'{name}.py').read_text()
    return {'code': s['code'], 'saved': s['code'] == now, 'conflict': now != s['disk'] and now != s['code']}


def save(folder: Path, name: str) -> None:
    s = st.session_state['open_files'][f'{Path(folder).name}/{name}']
    (Path(folder) / f'{name}.py').write_text(s['code'])
    s['disk'] = s['code']


def status(state: dict) -> None:
    if state['conflict']:
        st.warning('This file changed on the disk since you opened it. **Reload** takes the disk version, **Save** keeps yours.')
    else:
        ui.caption('Saved' if state['saved'] else 'Not saved yet. Test and Evaluate save it for you.')
