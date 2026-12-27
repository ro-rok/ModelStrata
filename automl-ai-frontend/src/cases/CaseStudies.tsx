import { Link } from 'react-router-dom';
import { Head } from '../app/parts';
import { SLUG, stroke, TITLE } from './stroke';

export default function CaseStudies() {
  const rf = stroke.results.random_forest;
  return (
    <>
      <Head title="Case Studies">Worked examples of pipelines that mislead, and of the correction. Each opens in the workbench.</Head>
      <div className="ps-case">
        <section className="ps-panel" aria-label={TITLE}>
          <h2>{TITLE}</h2>
          <p>
            An earlier notebook balanced the classes before splitting the data. Its random forest reports a ROC-AUC of{' '}
            {rf.contaminated.mean.roc_auc.toFixed(3)} in that order and {rf.corrected.mean.roc_auc.toFixed(3)} when the split comes first.
          </p>
          <Link className="btn is-primary" to={`/case-studies/${SLUG}`}>Open the case study</Link>
        </section>
      </div>
    </>
  );
}
