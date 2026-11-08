import { Suspense } from "react";
import LandscapePage from "./LandscapePage";
import { Loading } from "@/components/States";

export default function Page() {
  return (
    <Suspense fallback={<Loading height={640} label="Loading map" />}>
      <LandscapePage />
    </Suspense>
  );
}
