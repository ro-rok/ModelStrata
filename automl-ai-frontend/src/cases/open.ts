// Puts a case study's data and pipeline into the workbench, using the same upload and save as anyone would.
import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { toApiError } from '../api/client';
import type { Recipe } from '../api/types';
import { useAssistant } from '../state/assistant';
import { useSession } from '../state/session';

export interface Sample {
  file: string;
  rows: number;
}

export function useOpenInWorkbench(sample: Sample) {
  const go = useNavigate();
  const loading = useSession((s) => s.status === 'loading');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  /** `save` false leaves the pipeline as an unsaved draft: the only way a leaking one can be shown. */
  const open = async (name: string, recipe: Recipe, save: boolean) => {
    setBusy(name);
    setError('');
    try {
      const current = useSession.getState();
      const already = current.status === 'ready' && current.data?.fileName === sample.file && current.data.rows === sample.rows;
      if (!already) {
        const res = await fetch(`${import.meta.env.BASE_URL}sample/${sample.file}`);
        if (!res.ok) throw new Error('sample');
        await current.upload(new File([await res.blob()], sample.file, { type: 'text/csv' }), () => {});
        useAssistant.getState().clear();
      }
      if (save) await useSession.getState().save(recipe);
      else useSession.getState().setDraft(recipe);
      go('/pipeline');
    } catch (e) {
      setError(toApiError(e).message);
    } finally {
      setBusy('');
    }
  };
  return { open, busy, error, blocked: loading || !!busy };
}
