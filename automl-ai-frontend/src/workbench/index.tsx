// The workbench: its addresses, session handling and pages inside one shell.
// Highlighter: near-black olive, with one fluorescent yellow for the training rows and the next thing to press.
import '@fontsource-variable/schibsted-grotesk/index.css';
import { lazy, Suspense } from 'react';
import { Navigate, Outlet, Route, Routes } from 'react-router-dom';
import { Banner, Boundary, Gate, NotFound } from '../app/frame';
import { Loading } from '../app/parts';
import { useShell } from '../app/logic';
import { MOVED, type PagePath } from '../app/pages';
import '../styles/app.css';
import './kit.css';
import './layout.css';
import './assistant.css';
import './highlighter.css';
import './motion/motion.css';
import { DatasetPage } from './Dataset';
import { EvaluationPage } from './Evaluation';
import { PipelinePage } from './Pipeline';
import { PredictPage } from './Predict';
import { Shell } from './Shell';
import { TrainingPage } from './Training';
import { AssistantPage, RecipesPage, WorkspacePage } from './Workspace';

// The recorded benchmarks come with these screens, so they load only when asked for.
const CaseStudiesPage = lazy(() => import('../cases/CaseStudies'));
const StrokeCasePage = lazy(() => import('../cases/StrokeCase'));

const PAGES: Record<PagePath, React.ComponentType> = {
  workspace: WorkspacePage,
  dataset: DatasetPage,
  pipeline: PipelinePage,
  training: TrainingPage,
  evaluation: EvaluationPage,
  predict: PredictPage,
  recipes: RecipesPage,
  assistant: AssistantPage,
  'case-studies': CaseStudiesPage,
};

function Frame() {
  const { path, page, ready } = useShell();
  return (
    <Shell path={path} ready={ready} banner={<Banner />}>
      <Boundary key={path}>
        <Suspense fallback={<Loading />}>{page?.needsData ? <Gate>{<Outlet />}</Gate> : <Outlet />}</Suspense>
      </Boundary>
    </Shell>
  );
}

export default function Workbench() {
  return (
    <Routes>
      <Route element={<Frame />}>
        {Object.entries(PAGES).map(([path, Page]) => (
          <Route key={path} path={path} element={<Page />} />
        ))}
        <Route path="case-studies/stroke-leakage" element={<StrokeCasePage />} />
        {Object.entries(MOVED).map(([from, to]) => (
          <Route key={from} path={from} element={<Navigate to={`/${to}`} replace />} />
        ))}
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
