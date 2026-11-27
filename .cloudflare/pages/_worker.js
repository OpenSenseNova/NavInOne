export default {
  fetch(request, env) {
    return env.NAVINONE_SITE.fetch(request);
  },
};
