import { notFound } from "next/navigation";
import { Workspace } from "@/components/workspace";

export default async function Page({ params }: { params: Promise<{ section: string }> }) {
  const { section } = await params;
  switch (section) {
    case "training":
    case "models":
    case "predictions":
    case "monitoring":
      return <Workspace section={section} />;
    default:
      notFound();
  }
}
