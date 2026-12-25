// The course as the page uses it: lessons.json with an index.

export function index({ modules }) {
  const lessons = modules.flatMap((module) => module.lessons.map((lesson) => Object.assign(lesson, { moduleOf: module })));
  return { modules, lessons, byId: new Map(lessons.map((lesson) => [lesson.id, lesson])) };
}

/** The lesson before or after this one, across modules. */
export const neighbor = (course, lesson, step) => course.lessons[course.lessons.indexOf(lesson) + step] ?? null;
