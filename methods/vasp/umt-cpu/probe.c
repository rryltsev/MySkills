#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    int rank, size, len, sum, different = 0;
    char host[MPI_MAX_PROCESSOR_NAME] = {0};
    if (argc != 3) return 2;
    int nodes = atoi(argv[1]), ppn = atoi(argv[2]);
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &len);
    if (size != nodes * ppn) MPI_Abort(MPI_COMM_WORLD, 3);
    char (*hosts)[MPI_MAX_PROCESSOR_NAME] = calloc(size, sizeof(*hosts));
    if (!hosts) MPI_Abort(MPI_COMM_WORLD, 4);
    MPI_Allgather(host, sizeof(host), MPI_CHAR, hosts, sizeof(host), MPI_CHAR, MPI_COMM_WORLD);
    int local = rank + 1;
    MPI_Allreduce(&local, &sum, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    for (int i = 0; i < size; i++) {
        int count = 0, first = 1;
        for (int j = 0; j < size; j++) {
            if (strcmp(hosts[i], hosts[j]) == 0) {
                count++;
                if (j < i) first = 0;
            }
        }
        if (count != ppn) MPI_Abort(MPI_COMM_WORLD, 5);
        different += first;
        if (rank == 0 && first) printf("host=%s ranks=%d\n", hosts[i], count);
    }
    if (different != nodes || sum != size * (size + 1) / 2) MPI_Abort(MPI_COMM_WORLD, 6);
    free(hosts);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    if (rank == 0) printf("MPI_OK nodes=%d ranks=%d sum=%d\n", nodes, size, sum);
    return 0;
}
