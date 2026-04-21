import { JobDetail } from "@/components/job-detail";
import { JobList } from "@/components/job-list";
import { ThemeToggle, useApplyTheme } from "@/components/theme-toggle";
import { UploadCard } from "@/components/upload-card";
import { useSelection } from "@/stores/selection";

function App() {
  useApplyTheme();
  const selectedJobId = useSelection((s) => s.selectedJobId);

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b">
        <div className="container flex h-14 items-center justify-between">
          <h1 className="text-base font-semibold">
            YOLOv8 + DeepSORT Tracking
          </h1>
          <ThemeToggle />
        </div>
      </header>
      <main className="container py-8">
        {selectedJobId ? (
          <JobDetail jobId={selectedJobId} />
        ) : (
          <div className="space-y-8">
            <section className="space-y-3">
              <h2 className="text-sm font-medium text-muted-foreground">
                새 작업 업로드
              </h2>
              <UploadCard />
            </section>
            <section className="space-y-3">
              <h2 className="text-sm font-medium text-muted-foreground">
                작업 목록
              </h2>
              <JobList />
            </section>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
