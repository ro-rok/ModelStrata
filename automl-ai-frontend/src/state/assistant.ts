// The conversation. Only the question, the screen and a column name leave the browser.
import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { streamReply, toApiError, type Creds } from '../api/client';

export interface Message {
  role: 'you' | 'assistant';
  text: string;
  failed?: boolean;
}

interface State {
  sessionId: string;
  messages: Message[];
  busy: boolean;
  open: boolean;
  setOpen: (open: boolean) => void;
  ask: (creds: Creds, question: string, context: { currentStep: string; column?: string }) => Promise<void>;
  stop: () => void;
  clear: () => void;
}

let running: AbortController | null = null;

export const useAssistant = create<State>()(
  persist(
    (set, get) => ({
      sessionId: '',
      messages: [],
      busy: false,
      open: false,
      setOpen: (open) => set({ open }),

      async ask(creds, question, context) {
        const text = question.trim();
        if (!text || get().busy) return;
        const earlier = get().sessionId === creds.id ? get().messages : [];
        set({
          sessionId: creds.id,
          busy: true,
          messages: [...earlier, { role: 'you', text }, { role: 'assistant', text: '' }],
        });
        const reply = (patch: Partial<Message>) =>
          set((s) => ({ messages: s.messages.map((m, i) => (i === s.messages.length - 1 ? { ...m, ...patch } : m)) }));
        const controller = (running = new AbortController());
        try {
          await streamReply(creds, text, context, (t) => reply({ text: t }), controller.signal);
        } catch (e) {
          if (!controller.signal.aborted) reply({ text: toApiError(e).message, failed: true });
        } finally {
          set({ busy: false });
        }
      },

      stop: () => running?.abort(),
      clear: () => {
        running?.abort();
        set({ messages: [], sessionId: '', busy: false });
      },
    }),
    {
      name: 'automl-assistant',
      version: 2,
      // Earlier versions stored messages in another shape.
      migrate: () => ({ sessionId: '', messages: [], open: false }),
      partialize: (s) => ({ sessionId: s.sessionId, messages: s.messages.slice(-40), open: s.open }),
    },
  ),
);
