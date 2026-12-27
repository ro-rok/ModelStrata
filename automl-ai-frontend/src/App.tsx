import { lazy, Suspense } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';

const HomePage = lazy(() => import('./site/HomePage'));
const Workbench = lazy(() => import('./workbench'));

export default function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={null}>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="*" element={<Workbench />} />
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}
