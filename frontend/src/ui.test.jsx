import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it } from 'vitest'
import { Dialog } from './ui'

globalThis.IS_REACT_ACT_ENVIRONMENT = true

it('keeps focus in a field when the dialog re-renders with a new onClose', async () => {
    const host = document.body.appendChild(document.createElement('div'))
    const root = createRoot(host)
    const render = (value) =>
        root.render(
            <Dialog open title="Form" onClose={() => {}}>
                <input aria-label="field" defaultValue={value} />
            </Dialog>
        )
    await act(async () => render('a'))
    const field = host.querySelector('input')
    field.focus()
    await act(async () => render('ab'))
    expect(document.activeElement).toBe(field)
    await act(async () => root.unmount())
    host.remove()
})
