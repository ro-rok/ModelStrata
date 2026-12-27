import { SUGGESTIONS, useChat } from './logic';
import { Button } from './parts';

export function Chat({ page, column }: { page: string; column?: string }) {
  const { messages: shown, busy, stop, clear, text, setText, end, send } = useChat(page, column);

  return (
    <div className="chat">
      <div className="chat-log" role="log" aria-label="Conversation">
        {!shown.length && (
          <ul className="sugg">
            {SUGGESTIONS.map((s) => (
              <li key={s}>
                <button type="button" onClick={() => send(s)}>
                  {s}
                </button>
              </li>
            ))}
          </ul>
        )}
        {shown.map((m, i) => (
          <div key={i} className={`msg is-${m.role} ${m.failed ? 'is-failed' : ''}`}>
            <b>{m.role === 'you' ? 'You' : 'Assistant'}</b>
            <p>{m.text || (busy ? 'Writing…' : '')}</p>
          </div>
        ))}
        <div ref={end} />
      </div>
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          send(text);
        }}
      >
        <label className="vh" htmlFor="ask">
          Your question
        </label>
        <textarea
          id="ask"
          rows={2}
          maxLength={2000}
          placeholder="Ask about this dataset, pipeline or result"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault();
              send(text);
            }
          }}
        />
        <div className="row">
          {busy ? (
            <Button icon="stop" onClick={stop}>
              Stop
            </Button>
          ) : (
            <Button primary icon="send" type="submit" disabled={!text.trim()}>
              Send
            </Button>
          )}
          {!!shown.length && (
            <Button quiet onClick={clear}>
              Clear
            </Button>
          )}
        </div>
      </form>
      <p className="hint">
        Answers come from a language model and can be wrong. Check numbers against the screens.
      </p>
    </div>
  );
}
